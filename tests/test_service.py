from basejump.core.service.agents.utils import parse_message


def test_message_parsing_keeps_thoughts_and_drops_tool_calls():
    text = """
    I will look up the claims tables first.

    Calling run_sql_1 with {"sql_query": "SELECT 1"}

    Plan:
    >> Filter for claims that are associated with the chronic condition "Type 2 Diabetes."
    - The filter "Type 2 Diabetes" is clear and matches the chronic condition value set.
    """
    # Plans were hidden while the SQL tool asked for them in a set format; one the model writes itself is a thought
    assert parse_message(text=text) == [
        "I will look up the claims tables first.",
        "Plan:",
        '>> Filter for claims that are associated with the chronic condition "Type 2 Diabetes."',
        '- The filter "Type 2 Diabetes" is clear and matches the chronic condition value set.',
    ]
