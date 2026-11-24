from html import escape


def wrap_as_data(tag: str, text: str, **attributes: str) -> str:
    # A source could contain the closing tag itself to make the rest of its text look like it is outside the data block.
    safe_text = text.replace(f"</{tag}>", f"[/{tag}]")
    attribute_text = "".join(f' {name}="{escape(value, quote=True)}"' for name, value in attributes.items())
    return f"<{tag}{attribute_text}>\n{safe_text}\n</{tag}>"
