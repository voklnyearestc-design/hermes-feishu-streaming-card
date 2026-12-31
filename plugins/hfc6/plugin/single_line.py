"""Single-line presentation for ordinary Feishu 2.0 replies built by the pinned task renderer."""
from __future__ import annotations

from .display.render import _colored_model_label, _format_count, _format_duration
from .facts import Facts, label


def _markdown(key, content, size="small"):
    return {"tag": "markdown", "element_id": key, "text_size": size, "content": content}


def _icon(token, color):
    return {"tag": "standard_icon", "token": token, "color": color}


def _note(key, text):
    return _markdown(key, f'<font color="grey">{text}</font>', "notation")


def _row(key, text, side):
    columns = [{"tag": "column", "width": "weighted", "weight": 1, "vertical_align": "center",
                "elements": [text]}]
    if side:
        columns.append({"tag": "column", "width": "auto", "vertical_align": "center", "elements": [side]})
    return {"tag": "column_set", "element_id": key, "flex_mode": "none",
            "horizontal_spacing": "8px", "columns": columns}


def _status(title, color, seconds, mist):
    if mist:
        text = _markdown("turn_state", f"<text_tag color='{color}'>{title}</text_tag>")
    else:
        icon = {"已完成": "yes_filled", "状态更新": "info_outlined", "已答复 · 已选拒绝": "info_outlined"}.get(title, "time_outlined")
        text = _markdown("turn_state", f'<font color="{color}">**{title}**</font>')
        text["icon"] = _icon(icon, color)
    time = _note("turn_elapsed", _format_duration(seconds)) if seconds > 0 else None
    return _row("turn_status", text, time)


def _usage(info: Facts, *, enabled, replay_a8: bool = False, muted: bool = False):
    """Keep punctuation inside the token pair. Only old receipts use a8 spacing."""
    def _wrap(value: str) -> str:
        return f'<font color="grey">{value}</font>' if muted else value

    fields = []
    name = label(info.model).rsplit("/", 1)[-1]
    if "model" in enabled and name and name.lower() != "unknown":
        colored = _colored_model_label(name)
        fields.append(_wrap(colored) if muted and "<font" not in colored else colored)
    if info.input_tokens is not None and info.output_tokens is not None:
        joiner = " · " if replay_a8 else "\u00a0·\u00a0"
        pair = [arrow + _format_count(getattr(info, key)) for key, arrow in
                (("input_tokens", "↑"), ("output_tokens", "↓")) if key in enabled]
        if pair:
            fields.append(_wrap(joiner.join(pair)))
    if "context" in enabled and info.used is not None and info.limit:
        below_one = 0 < info.used * 100 < info.limit
        percent = "<1%" if below_one and not replay_a8 else f"{round(info.used / info.limit * 100)}%"
        fields.append(_wrap(f"ctx\u00a0{_format_count(info.used)}/{_format_count(info.limit)}\u00a0{percent}"))
    if "output_rate" in enabled and info.rate and info.output_tokens is not None:
        from .display.render import _format_output_rate
        rate = _format_output_rate({"output_tokens": info.output_tokens, "output_tps": info.rate,
                                    "rate_basis": info.basis})
        if rate:
            fields.append(_wrap(rate))
    if "subscription_usage" in enabled and info.quota:
        from .display.subscription_usage import uses_codex_subscription
        if uses_codex_subscription(info.model, info.provider):
            fields.append(_wrap(info.quota))
    separator = " · " if replay_a8 else "\u3000"
    return _markdown("footer", separator.join(fields), "notation") if fields else None


def _usage_a7(info: Facts, panel):
    """Read-only reconstruction of a7 receipts, selected by their payload digest."""
    fields, details = [], []
    tokens = ""
    model, provider = label(info.model), label(info.provider)
    if model and model != "Unknown":
        route = model if not provider or model.startswith(provider + "/") else f"{provider}/{model}"
        leaf = model.rsplit("/", 1)[-1] or model
        # Only translate a known model id. Preserve unknown ids and version suffixes.
        name = "DeepSeek V4.1 Flash" if leaf.lower() == "deepseek-v4.1-flash" else leaf
        fields.append(name)
        if panel is not None and route != name:
            details.append(route)
    if info.input_tokens is not None and info.output_tokens is not None:
        tokens = f"↑{_format_count(info.input_tokens)}　↓{_format_count(info.output_tokens)}"
    if info.used is not None and info.limit:
        if panel is None:
            # Let a narrow footer wrap before the context, not after its label.
            fields.append(f"ctx\u00a0{_format_count(info.used)}/{_format_count(info.limit)}")
        else:
            used, limit = info.used, info.limit
            percent = "不足 0.1%" if 0 < used * 1000 < limit else f"{used / limit:.1%}"
            details.append(f"上下文 {used:,} / {limit:,} · {percent}")
    if details:
        panel["elements"].append(_markdown("turn_details", "\n".join(details)))
    model = "　".join(fields)
    if model and tokens:
        return _row("footer", _note("turn_model", model), _note("turn_tokens", tokens))
    return _note("footer", model or tokens) if model or tokens else None


def apply(card, *, seconds: int, info: Facts | None, final: bool, mist: bool, replay_a7: bool,
          replay_a8: bool = False, refined: bool = False, fields=()) -> None:
    """Restyle known task states in place. Never infer a state from the answer or a tool."""
    header = card.get("header", {})
    color = header.get("template")
    title = header.get("title", {}).get("content", "").removeprefix("Hermes Agent · ")
    allowed = {("blue", "执行中"), ("blue", "思考中"), ("blue", "状态更新"), ("green", "已完成")}
    if refined:
        allowed |= {("red", "已停止"), ("default", "等待新进展"), ("default", "等待状态同步")}
    if (color, title) not in allowed:
        return
    soft = mist or refined
    tag_color = "neutral" if color == "default" else color
    elements = card["body"]["elements"]
    panel = next((e for e in elements if e.get("element_id") == "auxiliary_timeline"), None)
    remove = {"footer", "main_divider"}
    if panel is not None:
        if soft:
            panel.update(padding="8px 12px 8px 12px" if refined else "8px 10px 8px 10px",
                         background_color="grey-50",
                         border={"color": "grey-100", "corner_radius": "8px"})
        else:
            panel.pop("border", None)
            panel["padding"] = "0px 0px 0px 0px"
        tools = info.tools if info else ()
        failed = sum(1 for t in tools if t.status in ("failed", "error", "blocked", "timeout", "cancelled", "interrupted"))
        if info and info.overflow:
            count = '　<font color="grey">超过 128 次工具调用</font>'
        elif refined and tools and failed:
            count = f'　<font color="grey">{len(tools)} 次工具</font> · <font color="red">{failed} 项异常</font>'
        elif tools:
            count = f'　<font color="grey">{len(tools)} 次工具调用</font>'
        else:
            count = ""
        heading = "**思考过程**" if refined and not tools else "**执行过程**"
        panel["header"].update(
            title={"tag": "markdown", "content": heading + count, "text_size": "small"},
            icon_position="left" if soft else "right",
            icon=_icon("right-small-ccm_outlined" if soft else "down-small-ccm_outlined", "grey"),
            icon_expanded_angle=90 if soft else 180,
        )
        # Collapse duplicate live rows only if the complete record is available
        # inside the panel. Failures and cancellations must stay visible.
        entries = [e for e in panel["elements"]
                   if e.get("element_id", "").startswith("auxiliary_timeline_toolentry_")]
        if tools and len(entries) == len(tools) and all(
                t.status in ("success", "running") or t.detail == "已选拒绝" for t in tools):
            remove.update(e.get("element_id") for e in elements
                          if e.get("element_id", "").startswith("tool_activity_"))
        # IM accepts the long V5 timeline keys, but CardKit rejects them with
        # 300301. This panel is replaced in full, never addressed by tool id.
        for index, row in enumerate(panel["elements"]):
            if row.get("element_id", "").startswith("auxiliary_timeline_reasoningentry_"):
                prefix = "**实时思考** · running\n"
                if row.get("content", "").startswith(prefix):
                    row["content"] = "**实时思考**\n" + row["content"][len(prefix):]
            if len(row.get("element_id", "")) > 20:
                row["element_id"] = f"history_{index}"
    if final and info and any(t.detail == "已选拒绝" for t in info.tools):
        title, tag_color = "已答复 · 已选拒绝", "blue"
    result = [_status(title, tag_color, seconds, soft)]
    for element in elements:
        if element.get("element_id") in remove:
            continue
        if element.get("element_id") == "tool_activity_summary":
            element["element_id"] = "tool_summary"
        if element is panel and len(result) > 1 and not soft:
            result.append({"tag": "hr", "element_id": "main_divider"})
        result.append(element)
    if final and info is not None:
        usage = (_usage_a7(info, panel) if replay_a7
                 else _usage(info, enabled=fields, replay_a8=replay_a8, muted=refined))
        if usage:
            if refined and len(result) > 1 and result[-1] is not panel:
                result.append({"tag": "hr", "element_id": "main_divider"})
            result.append(usage)
    del card["header"]
    card["body"].update(
        elements=result,
        vertical_spacing="10px" if soft else "12px",
        padding="14px 16px 14px 16px" if refined else ("12px 14px 12px 14px" if mist else "14px 16px 14px 16px"),
    )
