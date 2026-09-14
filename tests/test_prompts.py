from evocap.prompts.rendering import render_messages_markdown


def test_render_messages_markdown_renders_string_and_multipart_content():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "### TASK_NAME: cube_lift"},
                {"type": "text", "text": "Lift the red cube."},
            ],
        },
    ]
    rendered = render_messages_markdown(messages)
    assert "## System" in rendered
    assert "You are a helpful assistant." in rendered
    assert "## User" in rendered
    assert "### TASK_NAME: cube_lift" in rendered
    assert "Lift the red cube." in rendered
    # Two sections, separated by a horizontal rule.
    assert rendered.count("---") == 1


def test_render_messages_markdown_handles_non_text_parts_defensively():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": "http://example.com/x.png"}]}]
    rendered = render_messages_markdown(messages)
    assert "non-text content part" in rendered
    assert "image_url" in rendered


def test_render_messages_markdown_empty_list_is_empty_string():
    assert render_messages_markdown([]) == ""
