"""Refined, headerless Feishu Card JSON 2.0 streaming card presentation.

Builds on the authoritative session view from ``card_view.task_presentation``
without mutating ``CardSession``, execution state, or authorization boundaries.
All emitted components, colors, and element IDs (<= 20 chars) stay strictly
within verified Feishu Card JSON 2.0 and CardKit streaming API constraints.
"""
from __future__ import annotations

import copy
import html
import math
import time as _time
from typing import Any

from .card_view import task_presentation
from .subscription_usage import uses_codex_subscription
from .turn_metrics import retained_output_rate

_DEFAULT_FOOTER_FIELDS = (
    "duration",
    "model",
    "input_tokens",
    "output_tokens",
    "context",
)

_MODEL_COLOR_PREFIXES = (
    (("gpt-", "o1", "o3"), "blue"),
    (("claude-",), "orange"),
    (("deepseek-", "deepseek/"), "indigo"),
    (("kimi-", "kimi/", "moonshot-"), "purple"),
    (("glm-",), "green"),
    (("hy3", "tencent/", "hunyuan"), "teal"),
)

_TOOL_ATTENTION_STATUSES = frozenset(
    {
        "failed",
        "error",
        "失败",
        "已失败",
        "错误",
        "blocked",
        "timeout",
        "cancelled",
        "canceled",
        "已取消",
        "取消",
        "interrupted",
    }
)

_TOOL_OK_OR_LIVE_STATUSES = frozenset(
    {
        "completed",
        "success",
        "succeeded",
        "ok",
        "已完成",
        "完成",
        "成功",
        "running",
        "执行中",
        "queued",
        "waiting",
        "display_handoff",
        "display_receipt",
    }
)


def _markdown(element_id: str, content: str, text_size: str = "small") -> dict[str, Any]:
    return {
        "tag": "markdown",
        "element_id": element_id,
        "text_size": text_size,
        "content": content,
    }


def _icon(token: str, color: str = "grey") -> dict[str, Any]:
    return {"tag": "standard_icon", "token": token, "color": color}


def _muted(text: str) -> str:
    return f'<font color="grey">{text}</font>'


def _safe_int(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, rem = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes}m{rem}s"
    if minutes:
        return f"{minutes}m{rem}s"
    return f"{rem}s"


def _format_scaled(value: int, factor: int, suffix: str) -> str:
    scaled = round(value / factor, 1)
    if scaled.is_integer():
        return f"{int(scaled)}{suffix}"
    return f"{scaled:.1f}{suffix}"


def _format_count(value: int) -> str:
    if value >= 1_000_000:
        return _format_scaled(value, 1_000_000, "m")
    if value >= 1_000:
        return _format_scaled(value, 1_000, "k")
    return str(value)


def _colored_model_leaf(model: str) -> str:
    leaf = str(model or "").strip().rsplit("/", 1)[-1]
    if not leaf or leaf.lower() == "unknown":
        return ""
    safe = html.escape(leaf, quote=True)
    normalized = leaf.lower()
    for prefixes, color in _MODEL_COLOR_PREFIXES:
        if normalized.startswith(prefixes):
            return f'<font color="{color}">{safe}</font>'
    return _muted(safe)


def _format_output_rate(tokens: dict[str, Any]) -> str:
    validated = retained_output_rate(tokens)
    if validated is None:
        return ""
    rate, basis = validated
    shown = f"{rate:.2g}" if rate < 1 else str(int(round(rate)))
    return f"~{shown} tok/s (流式)" if basis == "decode" else f"~{shown} tok/s (含TTFT)"


def _elapsed_seconds(session: Any, *, now: float) -> float:
    if session.status in {"completed", "failed"}:
        try:
            duration = float(session.duration)
        except (TypeError, ValueError):
            return 0.0
        return duration if math.isfinite(duration) and duration > 0 else 0.0
    created_at = getattr(session, "created_at", 0)
    if (
        isinstance(created_at, (int, float))
        and not isinstance(created_at, bool)
        and math.isfinite(created_at)
        and created_at > 0
        and math.isfinite(now)
    ):
        return max(0.0, now - float(created_at))
    return 0.0


def _build_status_row(
    session: Any,
    *,
    label: str,
    color: str,
    elapsed: float,
    show_duration: bool,
) -> dict[str, Any]:
    tag_color = "neutral" if color in {"grey", "default"} else color
    state_md = f"<text_tag color='{tag_color}'>{html.escape(label, quote=False)}</text_tag>"
    if getattr(session, "delivery_kind", "") == "notice":
        notice_title = str(getattr(session, "notice_title", "") or "").strip()
        if notice_title:
            safe_title = html.escape(notice_title, quote=False)
            state_md += f"\u3000**{safe_title}**"
    columns: list[dict[str, Any]] = [
        {
            "tag": "column",
            "width": "weighted",
            "weight": 1,
            "vertical_align": "center",
            "elements": [_markdown("turn_state", state_md, "small")],
        }
    ]
    if show_duration and elapsed >= 1.0:
        columns.append(
            {
                "tag": "column",
                "width": "auto",
                "vertical_align": "center",
                "elements": [
                    _markdown("turn_elapsed", _muted(_format_duration(elapsed)), "notation")
                ],
            }
        )
    return {
        "tag": "column_set",
        "element_id": "turn_status",
        "flex_mode": "none",
        "horizontal_spacing": "8px",
        "columns": columns,
    }


def _build_refined_footer(
    session: Any,
    *,
    enabled: set[str],
    now: float,
) -> dict[str, Any] | None:
    interaction = getattr(session, "active_interaction", None)
    if interaction is not None and interaction.status == "pending":
        expires_at = getattr(interaction, "expires_at", 0)
        remaining = max(0.0, float(expires_at) - now) if expires_at else 300.0
        minutes = max(1, int(math.ceil(remaining / 60.0)))
        return _markdown("footer", _muted(f"⏳ {minutes} 分钟后过期"), "notation")

    if session.status not in {"completed", "failed"}:
        return None

    groups: list[str] = []
    model_raw = str(getattr(session, "model", "") or "").strip()
    provider_raw = str(getattr(session, "provider", "") or "").strip()
    if "model" in enabled:
        model_label = _colored_model_leaf(model_raw)
        if model_label:
            groups.append(model_label)

    tokens = session.tokens if isinstance(getattr(session, "tokens", None), dict) else {}
    has_in = "input_tokens" in tokens
    has_out = "output_tokens" in tokens
    if has_in or has_out:
        pair: list[str] = []
        if "input_tokens" in enabled and has_in:
            pair.append(f"↑{_format_count(_safe_int(tokens.get('input_tokens')))}")
        if "output_tokens" in enabled and has_out:
            pair.append(f"↓{_format_count(_safe_int(tokens.get('output_tokens')))}")
        if pair:
            groups.append(_muted("\u00a0·\u00a0".join(pair)))

    context = session.context if isinstance(getattr(session, "context", None), dict) else {}
    max_ctx = _safe_int(context.get("max_tokens"))
    if "context" in enabled and max_ctx > 0 and "used_tokens" in context:
        used_ctx = _safe_int(context.get("used_tokens"))
        if 0 < used_ctx * 100 < max_ctx:
            percent = "<1%"
        else:
            percent = f"{round(used_ctx / max_ctx * 100)}%"
        groups.append(
            _muted(f"ctx\u00a0{_format_count(used_ctx)}/{_format_count(max_ctx)}\u00a0{percent}")
        )

    if "output_rate" in enabled and tokens:
        rate = _format_output_rate(tokens)
        if rate:
            groups.append(_muted(rate))

    if "subscription_usage" in enabled:
        quota = str(getattr(session, "subscription_usage", "") or "").strip()
        if quota and uses_codex_subscription(model_raw, provider_raw):
            groups.append(_muted(html.escape(quota, quote=False)))

    if not groups:
        return None
    return _markdown("footer", "\u3000".join(groups), "notation")


def _style_timeline_panel(
    panel: dict[str, Any],
    session: Any,
    elements: list[dict[str, Any]],
) -> set[str]:
    """Refine the collapsible timeline panel and return redundant live element IDs to drop."""
    panel["padding"] = "8px 12px 8px 12px"
    panel["background_color"] = "grey-50"
    panel["border"] = {"color": "grey-100", "corner_radius": "8px"}

    tools = list(getattr(session, "tools", {}).values())
    tool_count = max(len(tools), int(getattr(session, "tool_count", 0) or 0))
    attention_count = sum(
        1
        for tool in tools
        if str(getattr(tool, "status", "") or "").strip().lower() in _TOOL_ATTENTION_STATUSES
    )
    if tool_count > 0 and attention_count > 0:
        header_md = (
            f"**执行过程**\u3000{_muted(f'{tool_count} 次工具')}"
            f' · <font color="red">{attention_count} 项异常</font>'
        )
    elif tool_count > 0:
        header_md = f"**执行过程**\u3000{_muted(f'{tool_count} 次工具调用')}"
    else:
        header_md = "**思考过程**"

    panel_header = panel.setdefault("header", {})
    panel_header.update(
        title={"tag": "markdown", "content": header_md, "text_size": "small"},
        vertical_align="center",
        icon_position="left",
        icon=_icon("right-small-ccm_outlined", "grey"),
        icon_expanded_angle=90,
    )

    panel_elements = panel.get("elements")
    remove_ids: set[str] = set()
    if isinstance(panel_elements, list):
        tool_entries = [
            row
            for row in panel_elements
            if isinstance(row, dict)
            and str(row.get("element_id", "")).startswith("auxiliary_timeline_toolentry_")
        ]
        if (
            tools
            and len(tool_entries) == len(tools)
            and all(
                str(getattr(tool, "status", "") or "").strip().lower()
                in _TOOL_OK_OR_LIVE_STATUSES
                for tool in tools
            )
        ):
            for elem in elements:
                eid = str(elem.get("element_id", ""))
                if eid.startswith("tool_activity_"):
                    remove_ids.add(eid)

        for index, row in enumerate(panel_elements):
            if not isinstance(row, dict):
                continue
            eid = str(row.get("element_id", ""))
            if eid.startswith("auxiliary_timeline_reasoningentry_"):
                prefix = "**实时思考** · running\n"
                content = row.get("content")
                if isinstance(content, str) and content.startswith(prefix):
                    row["content"] = "**实时思考**\n" + content[len(prefix) :]
            if len(eid) > 20:
                row["element_id"] = f"history_{index}"
    return remove_ids


def apply_refined_presentation(
    card: dict[str, Any],
    session: Any,
    *,
    footer_fields: list[str] | tuple[str, ...] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Transform a task-rendered JSON 2.0 card into the refined streaming card style."""
    result = copy.deepcopy(card)
    if result.get("schema") != "2.0":
        return result
    if getattr(session, "delivery_kind", "") == "cron":
        return result

    body = result.get("body")
    if not isinstance(body, dict):
        return result
    elements = body.get("elements")
    if not isinstance(elements, list):
        return result

    clock = _time.time() if now is None else now
    view = task_presentation(session, now=clock)
    enabled_fields = set(_DEFAULT_FOOTER_FIELDS if footer_fields is None else footer_fields)
    elapsed = _elapsed_seconds(session, now=clock)

    status_row = _build_status_row(
        session,
        label=view.label,
        color=view.color,
        elapsed=elapsed,
        show_duration="duration" in enabled_fields,
    )

    remove_ids: set[str] = {"footer", "main_divider"}
    panel = next(
        (e for e in elements if isinstance(e, dict) and e.get("element_id") == "auxiliary_timeline"),
        None,
    )
    if panel is not None:
        remove_ids.update(_style_timeline_panel(panel, session, elements))

    rebuilt: list[dict[str, Any]] = [status_row]
    for elem in elements:
        if not isinstance(elem, dict):
            continue
        eid = str(elem.get("element_id", ""))
        if eid in remove_ids:
            continue
        if eid == "tool_activity_summary":
            elem["element_id"] = "tool_summary"
        elif eid == "task_observation":
            content = str(elem.get("content", "")).strip()
            if content and not content.startswith(">"):
                elem["content"] = f"> {_muted(content)}"
        elif eid == "task_action":
            content = str(elem.get("content", "")).strip()
            if content and "<font" not in content:
                elem["content"] = _muted(content)
        rebuilt.append(elem)

    footer = _build_refined_footer(session, enabled=enabled_fields, now=clock)
    if footer is not None:
        # Only add a subtle divider when the footer follows plain body text directly;
        # the grey-50 collapsible panel already provides visual separation.
        if len(rebuilt) > 1 and rebuilt[-1].get("element_id") != "auxiliary_timeline":
            rebuilt.append({"tag": "hr", "element_id": "main_divider"})
        rebuilt.append(footer)

    result.pop("header", None)
    body["elements"] = rebuilt
    body["vertical_spacing"] = "10px"
    body["padding"] = "14px 16px 14px 16px"
    return result
