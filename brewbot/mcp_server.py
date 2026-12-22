"""
MTG MCP Server
==============
An MCP server that provides tools for querying Magic: The Gathering data
from Scryfall (card database), Commander Spellbook (combo database),
and the MTG Comprehensive Rules (via local RAG).

This server enables Claude to help with:
- Card lookups and searches using Scryfall's powerful syntax
- Finding combos for Commander/EDH decks
- Checking card rulings and legality
- Answering rules questions using the Comprehensive Rules

Setup:
1. pip install -r requirements.txt
2. python -m brewbot.ingest.rules_ingestion  (to download and index the rules)
3. Add to Claude Desktop config
"""

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Optional, List
from enum import Enum
import httpx
import json
import asyncio

# Shared, framework-agnostic helpers (single source of truth in mtg_tools.py).
from brewbot.rules import brackets
from brewbot.mtg_tools import _identity_letters, _parse_decklist_to_main, import_deck_url, DeckImportError, resolve_card
from brewbot import paths

# =============================================================================
# SERVER INITIALIZATION
# =============================================================================

mcp = FastMCP("mtg_mcp")

# API base URLs
SCRYFALL_API = "https://api.scryfall.com"
SPELLBOOK_API = "https://backend.commanderspellbook.com"

# Required headers for Scryfall (they require User-Agent)
SCRYFALL_HEADERS = {
    "User-Agent": "MTG-MCP-Server/1.0",
    "Accept": "application/json"
}

# Path to the rules database (created by rules_ingestion.py)
RULES_DB_PATH = paths.RULES_DB


# =============================================================================
# RULES DATABASE SETUP (Lazy Loading)
# =============================================================================

# We use lazy loading so the server starts fast even if the DB isn't ready
_rules_collection = None

def get_rules_collection():
    """
    Lazily loads the ChromaDB collection for rules search.
    
    Returns None if the database hasn't been created yet.
    This allows the server to run even without the rules database.
    """
    global _rules_collection
    
    # Return cached collection if we already loaded it
    if _rules_collection is not None:
        return _rules_collection
    
    # Check if the database exists
    if not RULES_DB_PATH.exists():
        return None
    
    try:
        # Import ChromaDB only when needed
        import chromadb
        from chromadb.utils import embedding_functions
        
        # Connect to the existing database
        client = chromadb.PersistentClient(path=str(RULES_DB_PATH))
        
        # Set up the same embedding function used during ingestion
        embedding_func = embedding_functions.DefaultEmbeddingFunction()  # ONNX all-MiniLM-L6-v2: same vectors, no PyTorch
        
        # Get the collection
        _rules_collection = client.get_collection(
            name="mtg_comprehensive_rules",
            embedding_function=embedding_func
        )
        
        return _rules_collection
        
    except Exception as e:
        # If anything goes wrong, just return None
        # The tool will show an appropriate error message
        print(f"Warning: Could not load rules database: {e}", flush=True)
        return None


# =============================================================================
# SHARED UTILITIES
# =============================================================================

async def make_scryfall_request(endpoint: str, params: dict = None) -> dict:
    """
    Makes a request to the Scryfall API with proper headers and rate limiting.
    
    Scryfall asks for 50-100ms between requests, so we add a small delay.
    This helper centralizes error handling for all Scryfall calls.
    """
    async with httpx.AsyncClient() as client:
        try:
            # Build the full URL
            url = f"{SCRYFALL_API}{endpoint}"
            
            # Make the request with required headers
            response = await client.get(
                url,
                params=params,
                headers=SCRYFALL_HEADERS,
                timeout=30.0
            )
            
            # Check for HTTP errors
            response.raise_for_status()
            
            # Small delay to respect rate limits
            await asyncio.sleep(0.1)
            
            # Scryfall's Game Changer / ban flags lag announcements: correct them from brackets.py
            return brackets.normalize_payload(response.json())
            
        except httpx.HTTPStatusError as e:
            # Return structured error info
            return {
                "error": True,
                "status_code": e.response.status_code,
                "message": _parse_scryfall_error(e.response)
            }
        except httpx.TimeoutException:
            return {"error": True, "message": "Request timed out. Please try again."}
        except Exception as e:
            return {"error": True, "message": f"Unexpected error: {str(e)}"}


async def make_spellbook_request(endpoint: str, params: dict = None) -> dict:
    """
    Makes a request to the Commander Spellbook API.
    
    This helper centralizes error handling for all Spellbook calls.
    """
    async with httpx.AsyncClient() as client:
        try:
            url = f"{SPELLBOOK_API}{endpoint}"
            
            response = await client.get(
                url,
                params=params,
                timeout=30.0
            )
            
            response.raise_for_status()
            return response.json()
            
        except httpx.HTTPStatusError as e:
            return {
                "error": True,
                "status_code": e.response.status_code,
                "message": f"API error: {e.response.status_code}"
            }
        except httpx.TimeoutException:
            return {"error": True, "message": "Request timed out. Please try again."}
        except Exception as e:
            return {"error": True, "message": f"Unexpected error: {str(e)}"}


async def make_spellbook_post(endpoint: str, data: dict) -> dict:
    """
    Makes a POST request to Commander Spellbook API.
    
    Some endpoints like find-my-combos require POST with JSON body.
    """
    async with httpx.AsyncClient() as client:
        try:
            url = f"{SPELLBOOK_API}{endpoint}"
            
            response = await client.post(
                url,
                json=data,
                timeout=60.0  # Longer timeout for combo searches
            )
            
            response.raise_for_status()
            return response.json()
            
        except httpx.HTTPStatusError as e:
            return {
                "error": True,
                "status_code": e.response.status_code,
                "message": f"API error: {e.response.status_code}"
            }
        except httpx.TimeoutException:
            return {"error": True, "message": "Request timed out. Please try again."}
        except Exception as e:
            return {"error": True, "message": f"Unexpected error: {str(e)}"}


async def _decklist_to_main(decklist_url, decklist_text):
    """
    Resolve a decklist (pasted text or URL) into the 'main' payload list.
    Returns (main, error_message). On success error_message is None.
    """
    if decklist_text:
        return _parse_decklist_to_main(decklist_text), None
    # URL import: Archidekt / Commander Template (Moxfield blocks automated access)
    try:
        imported = await import_deck_url(decklist_url)
    except DeckImportError as e:
        return None, f"{e} Otherwise, paste the decklist text instead (one card per line)."
    return [{"card": n, "quantity": q} for q, n in imported["cards"]], None


def _parse_scryfall_error(response) -> str:
    """
    Extracts a human-readable error message from Scryfall error responses.
    """
    try:
        data = response.json()
        # Scryfall returns errors with 'details' field
        return data.get("details", f"HTTP {response.status_code}")
    except:
        return f"HTTP {response.status_code}"


def format_card_markdown(card: dict) -> str:
    """
    Formats a Scryfall card object as readable markdown.
    
    This helper extracts the most useful info and presents it clearly.
    """
    lines = []
    
    # Card name and mana cost
    name = card.get("name", "Unknown")
    mana_cost = card.get("mana_cost", "")
    lines.append(f"## {name} {mana_cost}")
    
    # Type line
    type_line = card.get("type_line", "")
    if type_line:
        lines.append(f"**{type_line}**")
    
    # Oracle text (the rules text on the card)
    oracle_text = card.get("oracle_text", "")
    if oracle_text:
        lines.append(f"\n{oracle_text}")
    
    # Power/Toughness for creatures
    power = card.get("power")
    toughness = card.get("toughness")
    if power and toughness:
        lines.append(f"\n**P/T:** {power}/{toughness}")
    
    # Loyalty for planeswalkers
    loyalty = card.get("loyalty")
    if loyalty:
        lines.append(f"\n**Starting Loyalty:** {loyalty}")
    
    # Set and rarity
    set_name = card.get("set_name", "")
    rarity = card.get("rarity", "").capitalize()
    if set_name:
        lines.append(f"\n*{set_name} ({rarity})*")
    
    # Legalities (just show Commander since that's our focus)
    legalities = card.get("legalities", {})
    commander_legal = legalities.get("commander", "unknown")
    lines.append(f"\n**Commander Legal:** {commander_legal}")
    
    # Price info (USD)
    prices = card.get("prices", {})
    usd = prices.get("usd")
    usd_foil = prices.get("usd_foil")
    if usd or usd_foil:
        price_parts = []
        if usd:
            price_parts.append(f"${usd}")
        if usd_foil:
            price_parts.append(f"${usd_foil} foil")
        lines.append(f"**Price:** {' / '.join(price_parts)}")
    
    # Scryfall URL for more details
    scryfall_uri = card.get("scryfall_uri", "")
    if scryfall_uri:
        lines.append(f"\n[View on Scryfall]({scryfall_uri})")
    
    return "\n".join(lines)


def format_combo_markdown(combo: dict) -> str:
    """
    Formats a Commander Spellbook combo as readable markdown.
    """
    lines = []
    
    # Combo ID for reference
    combo_id = combo.get("id", "unknown")
    lines.append(f"## Combo #{combo_id}")
    
    # Cards involved
    uses = combo.get("uses", [])
    if uses:
        card_names = [u.get("card", {}).get("name", "Unknown") for u in uses]
        lines.append(f"\n**Cards:** {', '.join(card_names)}")
    
    # Color identity
    identity = combo.get("identity", "")
    if identity:
        lines.append(f"**Color Identity:** {identity}")
    
    # Prerequisites (what you need to set up)
    requires = combo.get("requires", [])
    if requires:
        lines.append("\n**Prerequisites:**")
        for req in requires:
            template = req.get("template", {})
            name = template.get("name", "")
            if name:
                lines.append(f"- {name}")
    
    # Steps to execute
    description = combo.get("description", "")
    if description:
        lines.append(f"\n**Steps:**\n{description}")
    
    # Results (what the combo does)
    produces = combo.get("produces", [])
    if produces:
        lines.append("\n**Results:**")
        for prod in produces:
            feature = prod.get("feature", {})
            name = feature.get("name", "")
            if name:
                lines.append(f"- {name}")
    
    # Bracket/power level
    bracket = combo.get("bracket", "")
    if bracket:
        lines.append(f"\n**Bracket:** {bracket}")
    
    # Link to Commander Spellbook
    lines.append(f"\n[View on Commander Spellbook](https://commanderspellbook.com/combo/{combo_id})")
    
    return "\n".join(lines)


# =============================================================================
# INPUT MODELS (Pydantic models for input validation)
# =============================================================================

class ResponseFormat(str, Enum):
    """Output format for tool responses."""
    MARKDOWN = "markdown"
    JSON = "json"


class ScryfallSearchInput(BaseModel):
    """
    Input for searching cards on Scryfall.
    
    The query uses Scryfall's search syntax which is very powerful.
    Examples:
    - 'c:blue t:creature' = blue creatures
    - 'o:draw cmc<=2' = cards with 'draw' in text, CMC 2 or less
    - 'id:simic t:legendary' = Simic identity legendary cards
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    query: str = Field(
        ...,
        description=(
            "Search query using Scryfall syntax. Examples: "
            "'c:green t:creature pow>=5' (green creatures with 5+ power), "
            "'o:\"draw a card\" id:izzet' (Izzet cards with draw effects), "
            "'t:legendary t:creature id:simic' (Simic legendary creatures)"
        ),
        min_length=1,
        max_length=500
    )
    
    limit: int = Field(
        default=10,
        description="Maximum number of results to return (1-50)",
        ge=1,
        le=50
    )

    commander_identity: Optional[str] = Field(
        default=None,
        description=(
            "Commander color identity as WUBRG letters (e.g. 'WB', 'GWU', 'C' for "
            "colorless). When set, results are HARD-restricted to cards legal in that "
            "identity. Always set this when finding cards to add to a specific deck."
        )
    )

    order: Optional[str] = Field(
        default=None,
        description=(
            "Sort order: 'name', 'released', 'set', 'rarity', 'color', "
            "'usd', 'cmc', 'power', 'toughness', 'edhrec' (by EDHREC rank)"
        )
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class ScryfallNamedInput(BaseModel):
    """Input for looking up a specific card by name."""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    name: str = Field(
        ...,
        description="Card name to look up (e.g., 'Lightning Bolt', 'Rhystic Study')",
        min_length=1,
        max_length=200
    )
    
    fuzzy: bool = Field(
        default=True,
        description=(
            "If True, allows fuzzy matching for typos/partial names. "
            "If False, requires exact name match."
        )
    )
    
    set_code: Optional[str] = Field(
        default=None,
        description="Optional 3-letter set code to get a specific printing (e.g., 'mh2', 'cmr')"
    )

    commander_identity: Optional[str] = Field(
        default=None,
        description=(
            "Optional commander color identity as WUBRG letters (e.g. 'WB'). When set, "
            "the result states whether this card is legal in that deck's color identity."
        )
    )

    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class ScryfallRandomInput(BaseModel):
    """Input for getting a random card."""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    query: Optional[str] = Field(
        default=None,
        description=(
            "Optional Scryfall query to filter random selection. "
            "Example: 't:creature c:red' for a random red creature"
        ),
        max_length=500
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class ScryfallRulingsInput(BaseModel):
    """Input for getting card rulings."""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    card_name: str = Field(
        ...,
        description="Name of the card to get rulings for",
        min_length=1,
        max_length=200
    )


class SpellbookSearchInput(BaseModel):
    """
    Input for searching combos on Commander Spellbook.
    
    You can search by card names, color identity, or combo results.
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    query: str = Field(
        ...,
        description=(
            "Search query. Can include card names, effects, or use their syntax: "
            "'card:\"Thassa's Oracle\"' for combos with that card, "
            "'result:infinite' for infinite combos"
        ),
        min_length=1,
        max_length=500
    )
    
    color_identity: Optional[str] = Field(
        default=None,
        description=(
            "Filter by color identity using WUBRG letters. "
            "Examples: 'UB' for Dimir, 'GUR' for Temur, 'WUBRG' for 5-color"
        )
    )
    
    limit: int = Field(
        default=10,
        description="Maximum number of combos to return (1-50)",
        ge=1,
        le=50
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class SpellbookFindCombosInput(BaseModel):
    """
    Input for finding combos that use specific cards.
    
    Provide a list of card names and find all combos that can be made with them.
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    cards: List[str] = Field(
        ...,
        description=(
            "List of card names to find combos for. "
            "Example: ['Thassa\\'s Oracle', 'Demonic Consultation']"
        ),
        min_length=1,
        max_length=100
    )
    
    limit: int = Field(
        default=10,
        description="Maximum number of combos to return (1-50)",
        ge=1,
        le=50
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )
    
    @field_validator('cards')
    @classmethod
    def validate_cards(cls, v: List[str]) -> List[str]:
        """Ensure card names are not empty strings."""
        return [card.strip() for card in v if card.strip()]


class SpellbookGetComboInput(BaseModel):
    """Input for getting details of a specific combo by ID."""
    model_config = ConfigDict(str_strip_whitespace=True)
    
    combo_id: str = Field(
        ...,
        description="The Commander Spellbook combo ID",
        min_length=1
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class SpellbookDecklistInput(BaseModel):
    """
    Input for finding combos in a decklist.
    
    Accepts either a URL to a deck or pasted card names.
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    decklist_url: Optional[str] = Field(
        default=None,
        description="URL to a decklist (Moxfield, Archidekt, Deckstats, TappedOut, etc.)"
    )
    
    decklist_text: Optional[str] = Field(
        default=None,
        description="Pasted decklist - one card per line, quantity optional (e.g., '1 Sol Ring' or just 'Sol Ring')"
    )
    
    limit: int = Field(
        default=10,
        description="Maximum number of combos to return (1-20)",
        ge=1,
        le=20
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class SpellbookBracketInput(BaseModel):
    """
    Input for estimating a deck's Commander bracket (power level).
    
    Accepts either a URL to a deck or pasted card names.
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    decklist_url: Optional[str] = Field(
        default=None,
        description="URL to a decklist (Moxfield, Archidekt, Deckstats, TappedOut, etc.)"
    )
    
    decklist_text: Optional[str] = Field(
        default=None,
        description="Pasted decklist - one card per line, quantity optional"
    )
    
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="Output format: 'markdown' for readable text, 'json' for raw data"
    )


class RulesSearchInput(BaseModel):
    """
    Input for searching the MTG Comprehensive Rules.
    
    Uses semantic search to find relevant rules for your question.
    """
    model_config = ConfigDict(str_strip_whitespace=True)
    
    query: str = Field(
        ...,
        description=(
            "Your rules question in natural language. Examples: "
            "'When can I cast instants?', "
            "'How does summoning sickness work?', "
            "'What happens when a creature has 0 toughness?'"
        ),
        min_length=3,
        max_length=500
    )
    
    num_results: int = Field(
        default=5,
        description="Number of relevant rules to return (1-15)",
        ge=1,
        le=15
    )


# =============================================================================
# SCRYFALL TOOLS
# =============================================================================

@mcp.tool(
    name="scryfall_search_cards",
    annotations={
        "title": "Search MTG Cards on Scryfall",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def scryfall_search_cards(params: ScryfallSearchInput) -> str:
    """
    Search for Magic: The Gathering cards using Scryfall's powerful search syntax.
    
    This tool queries Scryfall's card database which contains every MTG card ever printed.
    The search syntax is very flexible - you can filter by color, type, text, CMC, and more.
    
    Common search operators:
    - c: or color: = card color (c:blue, c:UR for blue/red)
    - id: or identity: = color identity for Commander (id:simic)
    - t: or type: = card type (t:creature, t:instant)
    - o: or oracle: = oracle text contains (o:"draw a card")
    - cmc: or mv: = mana value (cmc<=3, cmc=5)
    - pow: and tou: = power/toughness (pow>=4)
    - r: or rarity: = rarity (r:mythic)
    - is:commander = can be a commander
    
    Args:
        params (ScryfallSearchInput): Search parameters including:
            - query (str): Scryfall search syntax query
            - limit (int): Max results to return (1-50)
            - order (str): Sort order (name, cmc, edhrec, etc.)
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Formatted card results or JSON data
    """
    # Hard-scope to the commander's color identity when provided.
    allowed = _identity_letters(params.commander_identity)
    query = params.query
    if allowed is not None:
        scope = f"id<={''.join(sorted(allowed)).lower()}" if allowed else "id:c"
        query = f"({params.query}) {scope}"

    # Build the query parameters
    api_params = {"q": query}

    if params.order:
        api_params["order"] = params.order

    # Make the API request
    result = await make_scryfall_request("/cards/search", api_params)

    # Handle errors
    if result.get("error"):
        return f"**Error:** {result.get('message', 'Unknown error')}"

    # Extract the cards from the response
    cards = result.get("data", [])
    # Belt-and-suspenders: guarantee color-identity legality on our side too.
    if allowed is not None:
        cards = [c for c in cards if set(c.get("color_identity", [])).issubset(allowed)]
    total = result.get("total_cards", len(cards))

    # Limit to requested number
    cards = cards[:params.limit]

    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps({"total": total, "cards": cards}, indent=2)

    # Markdown format
    header = f"**Found {total} cards** (showing {len(cards)})"
    if allowed is not None:
        header += f" — all legal in a {params.commander_identity.upper()} deck"
    lines = [header + "\n"]

    for card in cards:
        lines.append(format_card_markdown(card))
        lines.append("\n---\n")

    return "\n".join(lines)


@mcp.tool(
    name="scryfall_get_card",
    annotations={
        "title": "Get MTG Card by Name",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def scryfall_get_card(params: ScryfallNamedInput) -> str:
    """
    Look up a specific Magic: The Gathering card by name.
    
    This is faster than searching when you know the exact card name.
    Supports fuzzy matching for typos or partial names.
    
    Args:
        params (ScryfallNamedInput): Lookup parameters including:
            - name (str): Card name to look up
            - fuzzy (bool): Allow fuzzy/partial matching
            - set_code (str): Optional set code for specific printing
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Card details or JSON data
    """
    # Build query parameters
    # Use 'fuzzy' for approximate matching, 'exact' for precise
    param_key = "fuzzy" if params.fuzzy else "exact"
    api_params = {param_key: params.name}
    
    if params.set_code:
        api_params["set"] = params.set_code
    
    # Make the API request
    result = await make_scryfall_request("/cards/named", api_params)
    others = []
    if result.get("error") and params.fuzzy and not params.set_code:
        # ambiguous ("Krenko") or a heavier typo: best match by EDHREC popularity
        async with httpx.AsyncClient() as client:
            card, others = await resolve_card(client, params.name)
        if card:
            result = card

    # Handle errors
    if result.get("error"):
        return f"**Error:** {result.get('message', 'Card not found. Try a different name or enable fuzzy matching.')}"
    
    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps(result, indent=2)

    md = format_card_markdown(result)
    if others:
        md = (f"*\"{params.name}\" matches several cards - showing the most-played. "
              f"Other matches: {', '.join(others)}.*\n\n") + md

    # Append a color-identity legality verdict when a commander identity is given.
    allowed = _identity_letters(params.commander_identity)
    if allowed is not None:
        ci_letters = result.get("color_identity", [])
        ci = "".join(ci_letters) or "C"
        if set(ci_letters).issubset(allowed):
            md += f"\n\n**Legality:** LEGAL in a {params.commander_identity.upper()} deck."
        else:
            md += (
                f"\n\n**Legality:** ILLEGAL in a {params.commander_identity.upper()} deck "
                f"(color identity {ci} is outside {params.commander_identity.upper()}). "
                f"Do NOT recommend this card."
            )

    return md


@mcp.tool(
    name="scryfall_random_card",
    annotations={
        "title": "Get Random MTG Card",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": False,  # Returns different results each time
        "openWorldHint": True
    }
)
async def scryfall_random_card(params: ScryfallRandomInput) -> str:
    """
    Get a random Magic: The Gathering card.
    
    Optionally filter the random selection with a Scryfall query.
    Great for discovery, challenges, or inspiration.
    
    Args:
        params (ScryfallRandomInput): Parameters including:
            - query (str): Optional Scryfall query to filter
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Random card details or JSON data
    """
    # Build query parameters
    api_params = {}
    if params.query:
        api_params["q"] = params.query
    
    # Make the API request
    result = await make_scryfall_request("/cards/random", api_params)
    
    # Handle errors
    if result.get("error"):
        return f"**Error:** {result.get('message', 'Could not get random card')}"
    
    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps(result, indent=2)
    
    return format_card_markdown(result)


@mcp.tool(
    name="scryfall_get_rulings",
    annotations={
        "title": "Get MTG Card or Keyword Rulings",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def scryfall_get_rulings(params: ScryfallRulingsInput) -> str:
    """
    Get official rulings for a Magic: The Gathering card or keyword ability.
    
    Rulings are official clarifications from Wizards of the Coast about
    how a card works. Useful for understanding complex interactions.
    
    If you pass a keyword ability name (like "myriad", "cascade", "mobilize"),
    this will automatically find a card with that keyword and return relevant rulings.
    
    Args:
        params (ScryfallRulingsInput): Parameters including:
            - card_name (str): Name of the card OR keyword ability to get rulings for
    
    Returns:
        str: List of rulings with dates
    """
    # Common MTG keywords that people might search rulings for
    # If they search for a keyword, we'll find a card with it and get those rulings
    KEYWORDS = {
        "myriad", "mobilize", "cascade", "annihilator", "afflict", "aftermath",
        "amass", "amplify", "ascend", "aura swap", "awaken", "backup", "banding",
        "bargain", "battalion", "battle cry", "bestow", "blitz", "bloodrush",
        "bloodthirst", "boast", "bushido", "buyback", "casualty", "celebration",
        "champion", "changeling", "channel", "choose a background", "cipher",
        "clash", "cleave", "companion", "compleated", "connive", "conspire",
        "convoke", "corrupted", "council's dilemma", "coup de grâce", "craft",
        "crew", "cumulative upkeep", "cycling", "dash", "daybound", "deathtouch",
        "decayed", "defender", "delve", "detain", "devoid", "devour", "disguise",
        "disturb", "doctor's companion", "domain", "double strike", "dredge",
        "echo", "embalm", "emerge", "eminence", "enchant", "encore", "enlist",
        "enrage", "entwine", "escalate", "escape", "eternalize", "evoke", "evolve",
        "exalted", "exploit", "explore", "extort", "fabricate", "fading",
        "fateful hour", "fathomless descent", "fear", "ferocious", "fight",
        "first strike", "flanking", "flash", "flashback", "flying", "food",
        "for mirrodin!", "forecast", "foretell", "formidable", "friends forever",
        "fuse", "goad", "graft", "gravestorm", "haste", "haunt", "hellbent",
        "heroic", "hexproof", "hidden agenda", "hideaway", "horsemanship",
        "improvise", "incubate", "indestructible", "infect", "initiative",
        "inspired", "intensity", "intimidate", "investigate", "jump-start",
        "kicker", "landfall", "landwalk", "learn", "level up", "lifelink",
        "living weapon", "madness", "magecraft", "manifest", "meld", "melee",
        "menace", "mentor", "metalcraft", "mill", "miracle", "modular",
        "monstrosity", "morbid", "morph", "mutate", "ninjutsu", "offering",
        "offspring", "outlast", "overload", "pack tactics", "paradox", "parley",
        "partner", "persist", "phasing", "pilot", "plot", "populate",
        "proliferate", "protection", "provoke", "prowess", "prowl", "radiance",
        "raid", "rampage", "ravenous", "reach", "rebound", "reconfigure",
        "recover", "reinforce", "renown", "replicate", "retrace", "revolt",
        "riot", "saddle", "scavenge", "scry", "shadow", "shroud", "skulk",
        "soulbond", "soulshift", "spectacle", "spell mastery", "splice",
        "split second", "squad", "storm", "strive", "sunburst", "support",
        "surge", "surveil", "suspend", "threshold", "totem armor", "toxic",
        "trample", "training", "transfigure", "transform", "transmute",
        "treasure", "tribute", "undaunted", "undying", "unearth", "unleash",
        "vanishing", "vigilance", "ward", "wither"
    }
    
    search_term = params.card_name.lower().strip()
    is_keyword = search_term in KEYWORDS
    
    # If it's a keyword, search for a card with that keyword first
    if is_keyword:
        # Search for a card with this keyword in its oracle text
        search_result = await make_scryfall_request(
            "/cards/search",
            {"q": f"o:{search_term}", "order": "edhrec"}
        )
        
        if not search_result.get("error"):
            cards = search_result.get("data", [])
            
            if cards:
                # Use the first (most popular) card with this keyword
                card = cards[0]
                card_id = card.get("id")
                actual_name = card.get("name")
                
                # Get rulings for this card
                rulings_result = await make_scryfall_request(f"/cards/{card_id}/rulings")
                
                if rulings_result.get("error"):
                    return f"**Error:** Could not get rulings for '{search_term}'"
                
                rulings = rulings_result.get("data", [])
                
                if not rulings:
                    return f"**No rulings found for the keyword '{search_term}'** (searched via {actual_name})."
                
                # Filter to rulings that mention the keyword (most relevant)
                keyword_rulings = [r for r in rulings if search_term in r.get("comment", "").lower()]
                
                # If we found keyword-specific rulings, prioritize those
                rulings_to_show = keyword_rulings if keyword_rulings else rulings
                
                lines = [f"## Rulings for '{search_term}' keyword (via {actual_name})\n"]
                
                for ruling in rulings_to_show:
                    date = ruling.get("published_at", "Unknown date")
                    comment = ruling.get("comment", "")
                    source = ruling.get("source", "wotc")
                    source_label = "Wizards of the Coast" if source == "wotc" else source.upper()
                    
                    lines.append(f"**{date}** ({source_label})")
                    lines.append(f"> {comment}\n")
                
                return "\n".join(lines)
        
        # If keyword search failed, return helpful message
        return f"**Error:** Could not find rulings for the keyword '{search_term}'. Try searching for a specific card with this ability."
    
    # Regular card lookup (not a keyword)
    card_result = await make_scryfall_request("/cards/named", {"fuzzy": params.card_name})
    
    if card_result.get("error"):
        return f"**Error:** Could not find card '{params.card_name}'"
    
    card_id = card_result.get("id")
    card_name = card_result.get("name")
    
    # Now get the rulings for this card
    rulings_result = await make_scryfall_request(f"/cards/{card_id}/rulings")
    
    if rulings_result.get("error"):
        return f"**Error:** {rulings_result.get('message', 'Could not get rulings')}"
    
    rulings = rulings_result.get("data", [])
    
    if not rulings:
        return f"**No rulings found for {card_name}.**\n\nThis card has no official rulings or clarifications."
    
    # Format the rulings
    lines = [f"## Rulings for {card_name}\n"]
    
    for ruling in rulings:
        date = ruling.get("published_at", "Unknown date")
        comment = ruling.get("comment", "")
        source = ruling.get("source", "wotc")
        
        # Format the source nicely
        source_label = "Wizards of the Coast" if source == "wotc" else source.upper()
        
        lines.append(f"**{date}** ({source_label})")
        lines.append(f"> {comment}\n")
    
    return "\n".join(lines)


# =============================================================================
# COMMANDER SPELLBOOK TOOLS
# =============================================================================

@mcp.tool(
    name="spellbook_search_combos",
    annotations={
        "title": "Search EDH Combos",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def spellbook_search_combos(params: SpellbookSearchInput) -> str:
    """
    Search for Commander/EDH combos on Commander Spellbook.
    
    Find combos by card names, effects, or color identity.
    Great for discovering new synergies for your decks.
    
    Args:
        params (SpellbookSearchInput): Search parameters including:
            - query (str): Search text (card names, effects, etc.)
            - color_identity (str): Filter by colors (e.g., 'UB', 'GUR')
            - limit (int): Max results to return (1-50)
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: List of combos or JSON data
    """
    # Build the search parameters
    # Commander Spellbook uses 'q' for the query parameter
    api_params = {"q": params.query, "limit": params.limit}
    
    if params.color_identity:
        # Format the color identity (needs to be uppercase)
        api_params["id"] = params.color_identity.upper()
    
    # Make the API request
    result = await make_spellbook_request("/variants", api_params)
    
    # Handle errors
    if result.get("error"):
        return f"**Error:** {result.get('message', 'Search failed')}"
    
    # The API returns a 'results' list
    combos = result.get("results", result) if isinstance(result, dict) else result
    
    # Handle case where result is a list directly
    if isinstance(combos, list):
        pass
    elif isinstance(combos, dict):
        combos = combos.get("results", [])
    else:
        combos = []
    
    combos = combos[:params.limit]
    
    if not combos:
        return "**No combos found.** Try a different search query or broader color identity."
    
    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps(combos, indent=2)
    
    # Markdown format
    lines = [f"**Found {len(combos)} combos**\n"]
    
    for combo in combos:
        lines.append(format_combo_markdown(combo))
        lines.append("\n---\n")
    
    return "\n".join(lines)


@mcp.tool(
    name="spellbook_find_combos_for_cards",
    annotations={
        "title": "Find Combos for Specific Cards",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def spellbook_find_combos_for_cards(params: SpellbookFindCombosInput) -> str:
    """
    Find all combos that can be made with a specific set of cards.
    
    This is perfect for checking what combos exist in your deck
    or discovering new combos when adding cards.
    
    Args:
        params (SpellbookFindCombosInput): Parameters including:
            - cards (List[str]): List of card names
            - limit (int): Max combos to return (1-50)
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Combos found with those cards or JSON data
    """
    # Build a search query with all card names
    # We search for combos containing any of these cards
    card_queries = [f'card:"{card}"' for card in params.cards]
    combined_query = " OR ".join(card_queries)
    
    # Make the API request
    api_params = {"q": combined_query, "limit": params.limit}
    result = await make_spellbook_request("/variants", api_params)
    
    # Handle errors
    if result.get("error"):
        return f"**Error:** {result.get('message', 'Search failed')}"
    
    # Extract combos
    combos = result.get("results", result) if isinstance(result, dict) else result
    
    if isinstance(combos, list):
        pass
    elif isinstance(combos, dict):
        combos = combos.get("results", [])
    else:
        combos = []
    
    combos = combos[:params.limit]
    
    if not combos:
        card_list = ", ".join(params.cards)
        return f"**No combos found** containing these cards: {card_list}\n\nThese cards may not have any documented combos, or try different card names."
    
    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps(combos, indent=2)
    
    # Markdown format
    card_list = ", ".join(params.cards)
    lines = [f"**Combos containing:** {card_list}\n"]
    lines.append(f"**Found {len(combos)} combos**\n")
    
    for combo in combos:
        lines.append(format_combo_markdown(combo))
        lines.append("\n---\n")
    
    return "\n".join(lines)


@mcp.tool(
    name="spellbook_get_combo",
    annotations={
        "title": "Get Combo Details by ID",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def spellbook_get_combo(params: SpellbookGetComboInput) -> str:
    """
    Get detailed information about a specific combo by its ID.
    
    Use this when you have a combo ID and want full details including
    prerequisites, steps, and results.
    
    Args:
        params (SpellbookGetComboInput): Parameters including:
            - combo_id (str): The Commander Spellbook combo ID
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Full combo details or JSON data
    """
    # Get the specific combo by ID
    result = await make_spellbook_request(f"/variants/{params.combo_id}")
    
    # Handle errors
    if result.get("error"):
        return f"**Error:** Could not find combo with ID '{params.combo_id}'"
    
    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps(result, indent=2)
    
    return format_combo_markdown(result)


@mcp.tool(
    name="spellbook_find_combos_in_decklist",
    annotations={
        "title": "Find Combos in Decklist",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def spellbook_find_combos_in_decklist(params: SpellbookDecklistInput) -> str:
    """
    Find all combos present in a decklist.
    
    Can accept either a URL to a deck (Moxfield, Archidekt, etc.)
    or a pasted list of card names.
    
    Args:
        params (SpellbookDecklistInput): Parameters including:
            - decklist_url (str): URL to a decklist
            - decklist_text (str): Pasted card list
            - limit (int): Max combos to return (1-20)
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Combos found in the decklist
    """
    if not params.decklist_url and not params.decklist_text:
        return "**Error:** Please provide either a decklist URL or pasted card list."

    main, err = await _decklist_to_main(params.decklist_url, params.decklist_text)
    if err:
        return f"**Error:** {err}"
    if not main:
        return "**Error:** Couldn't parse any cards from that decklist."

    # Find combos via the find-my-combos endpoint (expects the 'main' format)
    result = await make_spellbook_post("/find-my-combos/", {"main": main})

    if result.get("error"):
        return f"**Error:** {result.get('message', 'Could not analyze decklist')}"

    results = result.get("results", {})
    included = results.get("included", []) or []
    almost = results.get("almostIncluded", []) or []
    identity = results.get("identity", "")

    # Format based on requested output
    if params.response_format == ResponseFormat.JSON:
        return json.dumps({
            "cards_analyzed": len(main),
            "color_identity": identity,
            "complete_combos": included[:params.limit],
            "almost_complete": almost[:params.limit]
        }, indent=2)

    if not included and not almost:
        return f"**No combos found** in this deck ({len(main)} cards analyzed, color identity {identity})."

    lines = [f"**Analyzed {len(main)} cards** (color identity {identity})\n"]

    # Show fully included combos first
    if included:
        lines.append(f"## Complete Combos ({len(included)} found)\n")
        for combo in included[:params.limit]:
            lines.append(format_combo_markdown(combo))
            lines.append("\n---\n")

    # Show "almost" combos (missing 1-2 pieces)
    remaining = params.limit - len(included)
    if almost and remaining > 0:
        lines.append(f"\n## Almost Complete (missing 1-2 pieces)\n")
        for combo in almost[:remaining]:
            lines.append(format_combo_markdown(combo))
            lines.append("\n---\n")

    return "\n".join(lines)


@mcp.tool(
    name="spellbook_estimate_bracket",
    annotations={
        "title": "Estimate Commander Bracket",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True
    }
)
async def spellbook_estimate_bracket(params: SpellbookBracketInput) -> str:
    """
    Estimate the Commander bracket (power level 1-5) for a decklist.
    
    The official WotC Commander brackets (beta, updated Dec 14, 2026):
    - Bracket 1: Exhibition - flavor first, ~9 turns, no GCs, no two-card combos, no MLD
    - Bracket 2: Battlecruiser - incremental wins, ~8 turns, no GCs, no two-card combos, no MLD
    - Bracket 3: Clash - up to 3 GCs (no fast-mana GCs), ~7 turns, no two-card combos, no MLD
    - Bracket 4: High-Power - up to 6 GCs (max 3 fast mana), ~5 turns, combos and extra turns OK, no MLD
    - Bracket 5: Unlimited - no restrictions (includes cEDH)
    
    Args:
        params (SpellbookBracketInput): Parameters including:
            - decklist_url (str): URL to a decklist
            - decklist_text (str): Pasted card list
            - response_format (str): 'markdown' or 'json'
    
    Returns:
        str: Bracket estimation with combo breakdown
    """
    if not params.decklist_url and not params.decklist_text:
        return "**Error:** Please provide either a decklist URL or pasted card list."

    main, err = await _decklist_to_main(params.decklist_url, params.decklist_text)
    if err:
        return f"**Error:** {err}"
    if not main:
        return "**Error:** Couldn't parse any cards from that decklist."

    # Call the bracket estimation endpoint (expects the 'main' format)
    result = await make_spellbook_post("/estimate-bracket/", {"main": main})

    if result.get("error"):
        return f"**Error:** {result.get('message', 'Could not estimate bracket')}"

    tag = result.get("bracketTag", "?")
    cards = [c for c in (result.get("cards") or []) if isinstance(c, dict)]
    combos = result.get("combos", []) or []

    # Spellbook's OWN power tiers (per its API schema) - not official bracket numbers.
    tag_names = {"E": "Exhibition", "C": "Core", "O": "Oddball", "P": "Powerful",
                 "S": "Spicy", "R": "Ruthless", "B": "Banned (contains a banned card)"}

    # Per-card flags (mirror the official bracket criteria) + combo flags. Spellbook
    # returns EVERY card in `cards`; only those flagged gameChanger are game changers.
    two_card = [c for c in combos if c.get("definitelyTwoCard") or c.get("arguablyTwoCard")]
    mld = any(c.get("massLandDenial") for c in cards + combos)
    extra_turns = any(c.get("extraTurn") or c.get("skipTurns") for c in cards + combos)
    locks = any(c.get("lock") or c.get("controlAllOpponents") for c in combos)

    # Game Changers from brackets.py (Spellbook's flags can lag an announcement).
    names_in = [c.get("card", {}).get("name") or "" for c in cards]
    gc_names = sorted({brackets.front(n) for n in names_in if brackets.is_game_changer(n)})
    gc_fast = [n for n in gc_names if brackets.gc_category(n) == "fast_mana"]

    if params.response_format == ResponseFormat.JSON:
        return json.dumps({
            "bracket_tag": tag,
            "bracket": tag_names.get(tag, tag),
            "cards_analyzed": len(main),
            "game_changers": gc_names,
            "game_changers_by_category": {n: brackets.gc_category(n) for n in gc_names},
            "combo_count": len(combos),
            "two_card_combos": len(two_card),
            "mass_land_denial": mld,
            "extra_turns": extra_turns,
            "locks": locks,
        }, indent=2)

    lines = [f"## Commander Spellbook power tier: **{tag} - {tag_names.get(tag, 'unknown')}**",
             "*Spellbook's own scale (Exhibition < Core < Oddball < Powerful < Spicy < Ruthless), not an official bracket number.*"]
    lines.append(f"*Cards analyzed: {len(main)}*\n")

    lines.append(f"**Game changers (official list):** {len(gc_names)} ({len(gc_fast)} Permanent Fast Mana)")
    if gc_names:
        lines.append(", ".join(f"{n} ({brackets.GC_CATEGORIES[brackets.gc_category(n)][0]})" for n in gc_names))

    lines.append(f"\n**Combos detected:** {len(combos)} (two-card: {len(two_card)} - barred in Brackets 1-3)")
    flags = []
    if mld:
        flags.append("mass land denial")
    if extra_turns:
        flags.append("extra turns")
    if locks:
        flags.append("lock / control-all-opponents")
    if flags:
        lines.append("**Bracket-raising elements:** " + ", ".join(flags))

    lines.append("\n*Weigh these signals against the official bracket criteria to place the deck:*\n\n"
                 + brackets.rules_text())
    return "\n".join(lines)


# =============================================================================
# COMPREHENSIVE RULES TOOL
# =============================================================================

@mcp.tool(
    name="mtg_rules_search",
    annotations={
        "title": "Search MTG Comprehensive Rules",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False  # Local database, not external
    }
)
async def mtg_rules_search(params: RulesSearchInput) -> str:
    """
    Search the MTG Comprehensive Rules using semantic search.
    
    This tool finds relevant rules from the official Comprehensive Rules
    document based on your question. Great for understanding game mechanics,
    resolving disputes, and learning edge cases.
    
    The search uses AI embeddings to find semantically relevant rules,
    not just keyword matching. Ask questions in natural language!
    
    Args:
        params (RulesSearchInput): Search parameters including:
            - query (str): Your rules question in natural language
            - num_results (int): Number of rules to return (1-15)
    
    Returns:
        str: Relevant rules with their rule numbers
    
    Note: Run `python -m brewbot.ingest.rules_ingestion` first to download and index the rules.
    """
    # Try to get the rules collection
    collection = get_rules_collection()
    
    # If no database, provide helpful error message
    if collection is None:
        return (
            "**Rules database not found.**\n\n"
            "To use this tool, you need to run the ingestion script first:\n"
            "```\n"
            "python -m brewbot.ingest.rules_ingestion\n"
            "```\n"
            "This will download the Comprehensive Rules and create the search index."
        )
    
    try:
        # Query the collection for relevant rules
        # ChromaDB will convert the query to an embedding and find similar rules
        results = collection.query(
            query_texts=[params.query],
            n_results=params.num_results
        )
        
        # Extract the results
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        
        if not documents:
            return f"**No relevant rules found for:** {params.query}\n\nTry rephrasing your question."
        
        # Format the results
        lines = [f"**Relevant rules for:** {params.query}\n"]
        
        for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), 1):
            rule_number = meta.get("rule_number", "Unknown")
            
            # Convert distance to a simple relevance indicator
            # Lower distance = more relevant
            # ChromaDB uses L2 distance by default
            relevance = "●●●" if dist < 0.5 else "●●○" if dist < 1.0 else "●○○"
            
            lines.append(f"### {rule_number} {relevance}")
            lines.append(f"{doc}\n")
        
        lines.append("---")
        lines.append("*Relevance: ●●● = High, ●●○ = Medium, ●○○ = Lower*")
        
        return "\n".join(lines)
        
    except Exception as e:
        return f"**Error searching rules:** {str(e)}"


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
