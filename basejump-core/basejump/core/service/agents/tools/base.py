import re
from abc import ABC, abstractmethod
from typing import Optional

from llama_index.core.tools import FunctionTool

from basejump.core.models import errors

# The longest tool description llama-index sends to the OpenAI, Azure OpenAI and Responses API models: with a
# longer one ToolMetadata.to_openai_tool raises, which fails the chat on its first LLM call
MAX_TOOL_DESCRIPTION_CHARS = 1024
# Followed by the connection's description, which tells the tools of several connections apart
DATA_SOURCE_DESCRIPTION_INTRO = " Here is a description of the SQL database connection: "
ELLIPSIS = "..."


def cut_at_word(text: str, max_chars: int) -> str:
    """Cut the text to at most max_chars characters at a word boundary and end it with an ellipsis when it is cut.

    A text with no word boundary in the room left is cut inside its first word.
    """
    if len(text) <= max_chars:
        return text
    room = max_chars - len(ELLIPSIS)
    if room <= 0:
        return ELLIPSIS[:max_chars]
    # The last whitespace that keeps the text within the room, which may be the character just after it
    boundary = max((match.start() for match in re.finditer(r"\s", text[: room + 1])), default=0)
    kept = text[:boundary] if boundary > 0 else text[:room]
    return kept.rstrip() + ELLIPSIS


def describe_tool(description: str, data_source_desc: Optional[str] = None) -> str:
    """The description of an agent tool, within the length the models accept whatever the connection's description.

    The connection's description, when there is one, follows the tool's own text and gets the room that text leaves:
    a longer one is cut at a word boundary. A tool's own text that is over the limit is a bug, so it raises.
    """
    data_source_desc = (data_source_desc or "").strip()
    fixed = description + (DATA_SOURCE_DESCRIPTION_INTRO if data_source_desc else "")
    if len(fixed) > MAX_TOOL_DESCRIPTION_CHARS:
        raise errors.InvariantViolation(
            f"The tool description is {len(fixed)} characters long without the connection's description, over the "
            f"limit of {MAX_TOOL_DESCRIPTION_CHARS}"
        )
    if not data_source_desc:
        return description
    return fixed + cut_at_word(data_source_desc, max_chars=MAX_TOOL_DESCRIPTION_CHARS - len(fixed))


class BaseTool(ABC):
    def __init__(self):
        pass

    @abstractmethod
    async def get_tools(self) -> list[FunctionTool]:
        pass
