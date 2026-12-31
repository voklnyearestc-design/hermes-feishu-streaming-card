"""Unit tests for the refined Feishu Card JSON 2.0 streaming card style."""
from __future__ import annotations

import copy
import json
import time

import pytest

from hermes_feishu_card.card_limits import inspect_card_limits, serialize_card_for_delivery
from hermes_feishu_card.cardkit import _text_partition
from hermes_feishu_card.config_rules import normalize_card_config, normalize_card_layout
from hermes_feishu_card.events import SidecarEvent
from hermes_feishu_card.preview import build_preview
from hermes_feishu_card.reading import explain_reading_config
from hermes_feishu_card.render import render_card, render_card_result
from hermes_feishu_card.render_options import card_render_options
from hermes_feishu_card.session import CardSession, InteractionOption, InteractionState


def _make_session(**values) -> CardSession:
    now = time.time()
    session = CardSession(
        conversation_id="refined-conv",
        message_id="refined-msg",
        chat_id="refined-chat",
        created_at=now - 12,
        updated_at=now - 1,
    )
    for key, item in values.items():
        setattr(session, key, item)
    return session


def _collect_element_ids(node) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        if "element_id" in node:
            found.append(str(node["element_id"]))
        for value in node.values():
            found.extend(_collect_element_ids(value))
    elif isinstance(node, list):
        for item in node:
            found.extend(_collect_element_ids(item))
    return found


def test_refined_streaming_thinking_and_running_states():
    now = time.time()
    thinking = _make_session(status="thinking", thinking_text="正在分析需求", created_at=now - 5, updated_at=now - 1)
    card_thinking = render_card(thinking, presentation="refined", stream_thinking_to_body=False)
    assert "header" not in card_thinking
    assert card_thinking["schema"] == "2.0"
    assert card_thinking["body"]["padding"] == "14px 16px 14px 16px"
    assert card_thinking["body"]["vertical_spacing"] == "10px"
    status_row = card_thinking["body"]["elements"][0]
    assert status_row["tag"] == "column_set"
    assert status_row["element_id"] == "turn_status"
    assert status_row["flex_mode"] == "none"
    assert "<text_tag color='blue'>思考中</text_tag>" in status_row["columns"][0]["elements"][0]["content"]
    assert '<font color="grey">5s</font>' in status_row["columns"][1]["elements"][0]["content"]
    assert not any(e.get("element_id") == "footer" for e in card_thinking["body"]["elements"])
    assert inspect_card_limits(card_thinking).safe

    # Streaming answer with active tool
    streaming = _make_session(status="streaming", answer_text="初步结论如下：", created_at=now - 9, updated_at=now - 1)
    streaming.apply(SidecarEvent.from_dict({
        "schema_version": "1",
        "event": "tool.updated",
        "sequence": 1,
        "platform": "feishu",
        "conversation_id": streaming.conversation_id,
        "message_id": streaming.message_id,
        "chat_id": streaming.chat_id,
        "created_at": now - 2,
        "data": {"tool_id": "t1", "name": "read_file", "status": "running", "detail": "读取配置"},
    }))
    card_stream = render_card(streaming, presentation="refined")
    assert "<text_tag color='blue'>执行中</text_tag>" in card_stream["body"]["elements"][0]["columns"][0]["elements"][0]["content"]
    panel = next(e for e in card_stream["body"]["elements"] if e.get("element_id") == "auxiliary_timeline")
    assert panel["background_color"] == "grey-50"
    assert panel["border"] == {"color": "grey-100", "corner_radius": "8px"}
    assert panel["header"]["icon_position"] == "left"
    assert "1 次工具调用" in panel["header"]["title"]["content"]
    assert inspect_card_limits(card_stream).safe


def test_refined_completed_short_reply_is_compact_without_empty_footer_or_divider():
    session = _make_session(status="completed", answer_text="好的，已处理完成。", duration=0)
    before = copy.deepcopy({k: v for k, v in vars(session).items()
                            if k not in {"thinking_normalizer", "answer_normalizer"}})
    card = render_card(session, presentation="refined")
    after = copy.deepcopy({k: v for k, v in vars(session).items()
                           if k not in {"thinking_normalizer", "answer_normalizer"}})
    assert after == before
    assert "header" not in card
    elements = card["body"]["elements"]
    assert len(elements) == 2
    status_row, body_md = elements
    assert "<text_tag color='green'>已完成</text_tag>" in status_row["columns"][0]["elements"][0]["content"]
    assert len(status_row["columns"]) == 1  # duration == 0 -> no right column
    assert body_md["content"] == "好的，已处理完成。"
    assert body_md["text_size"] == "normal"
    assert inspect_card_limits(card).safe


def test_refined_completed_rich_reply_with_tools_and_muted_footer():
    now = time.time()
    session = _make_session(
        model="deepseek/deepseek-v4-pro",
        provider="deepseek",
        answer_text="## 核对完成\n\n一切正常。\n\n```python\nprint('ok')\n```",
        tokens={"input_tokens": 4200, "output_tokens": 680},
        context={"used_tokens": 640, "max_tokens": 1_000_000},
        subscription_usage="5h 26% · weekly 89%",
    )
    session.apply(SidecarEvent.from_dict({
        "schema_version": "1",
        "event": "tool.updated",
        "sequence": 1,
        "platform": "feishu",
        "conversation_id": session.conversation_id,
        "message_id": session.message_id,
        "chat_id": session.chat_id,
        "created_at": now - 5,
        "data": {"tool_id": "t1", "name": "read_file", "status": "completed", "detail": "读取清单"},
    }))
    session.status = "completed"
    session.duration = 84
    card = render_card(session, presentation="refined", footer_fields=[
        "duration", "model", "input_tokens", "output_tokens", "context", "subscription_usage"
    ])
    elements = card["body"]["elements"]
    status_row = elements[0]
    assert "<text_tag color='green'>已完成</text_tag>" in status_row["columns"][0]["elements"][0]["content"]
    assert '<font color="grey">1m24s</font>' in status_row["columns"][1]["elements"][0]["content"]

    # Footer follows collapsible panel directly without a redundant hr divider
    assert elements[-2]["element_id"] == "auxiliary_timeline"
    assert elements[-1]["element_id"] == "footer"
    assert not any(e.get("tag") == "hr" for e in elements)

    footer = elements[-1]
    assert footer["text_size"] == "notation"
    assert '<font color="indigo">deepseek-v4-pro</font>' in footer["content"]
    assert '<font color="grey">↑4.2k\u00a0·\u00a0↓680</font>' in footer["content"]
    assert '<font color="grey">ctx\u00a0640/1m\u00a0<1%</font>' in footer["content"]
    # Duration must not be duplicated in footer; non-Codex quota must stay hidden
    assert "1m24s" not in footer["content"]
    assert "weekly" not in footer["content"]
    assert serialize_card_for_delivery(card)


def test_refined_completed_without_panel_keeps_subtle_divider_before_footer():
    session = _make_session(
        status="completed",
        duration=4,
        model="openai-codex/gpt-5.4",
        provider="openai-codex",
        answer_text="已完成检查。",
        tokens={"input_tokens": 500, "output_tokens": 120},
        subscription_usage="5h 12%",
    )
    card = render_card(
        session,
        presentation="refined",
        footer_fields=["duration", "model", "input_tokens", "output_tokens", "subscription_usage"],
    )
    elements = card["body"]["elements"]
    assert [e.get("element_id") for e in elements] == ["turn_status", "main_content", "main_divider", "footer"]
    assert '<font color="blue">gpt-5.4</font>' in elements[-1]["content"]
    assert '<font color="grey">5h 12%</font>' in elements[-1]["content"]


def test_refined_error_stopped_state_and_failed_tool_badge():
    now = time.time()
    session = _make_session(
        answer_text="已保留前半部分结果。\n\n> 上游连接中断，请重试。",
    )
    for idx, status in enumerate(("completed", "failed"), 1):
        session.apply(SidecarEvent.from_dict({
            "schema_version": "1",
            "event": "tool.updated",
            "sequence": idx,
            "platform": "feishu",
            "conversation_id": session.conversation_id,
            "message_id": session.message_id,
            "chat_id": session.chat_id,
            "created_at": now - 3,
            "data": {"tool_id": f"t{idx}", "name": "terminal", "status": status, "detail": "执行命令"},
        }))
    session.status = "failed"
    session.duration = 18
    card = render_card(session, presentation="refined")
    elements = card["body"]["elements"]
    assert "<text_tag color='red'>已停止</text_tag>" in elements[0]["columns"][0]["elements"][0]["content"]
    assert '<font color="grey">18s</font>' in elements[0]["columns"][1]["elements"][0]["content"]
    panel = next(e for e in elements if e.get("element_id") == "auxiliary_timeline")
    assert "2 次工具" in panel["header"]["title"]["content"]
    assert '<font color="red">1 项异常</font>' in panel["header"]["title"]["content"]
    assert "已保留前半部分结果" in json.dumps(card, ensure_ascii=False)
    assert inspect_card_limits(card).safe


def test_refined_silence_waiting_reconnecting_and_notice_states():
    now = time.time()
    waiting = _make_session(status="thinking", created_at=now - 150, updated_at=now - 130)
    card_wait = render_card(waiting, presentation="refined")
    assert "<text_tag color='neutral'>等待新进展</text_tag>" in card_wait["body"]["elements"][0]["columns"][0]["elements"][0]["content"]
    obs = next(e for e in card_wait["body"]["elements"] if e.get("element_id") == "task_observation")
    assert obs["content"].startswith('> <font color="grey">')

    reconnecting = _make_session(status="failed", presentation_state="reconnecting", answer_text="保留内容")
    card_reconn = render_card(reconnecting, presentation="refined")
    assert "<text_tag color='neutral'>等待状态同步</text_tag>" in card_reconn["body"]["elements"][0]["columns"][0]["elements"][0]["content"]

    notice = _make_session(
        status="completed",
        delivery_kind="notice",
        notice_title="配置检查",
        answer_text="配置文件读取正常。",
    )
    card_notice = render_card(notice, presentation="refined")
    state_md = card_notice["body"]["elements"][0]["columns"][0]["elements"][0]["content"]
    assert "<text_tag color='green'>已完成</text_tag>" in state_md
    assert "**配置检查**" in state_md


def test_refined_cardkit_ids_and_streaming_structural_stability():
    now = time.time()
    s1 = _make_session(status="streaming", answer_text="第一段输出", created_at=now - 5, updated_at=now - 1)
    s2 = _make_session(status="streaming", answer_text="第一段输出，继续补充第二段内容", created_at=now - 5, updated_at=now - 1)
    c1 = render_card(s1, presentation="refined")
    c2 = render_card(s2, presentation="refined")

    for card in (c1, c2):
        ids = _collect_element_ids(card)
        assert len(ids) == len(set(ids))
        assert all(1 <= len(eid) <= 20 for eid in ids)

    # Identical structural skeleton allows CardKit incremental /elements/{id}/content updates
    struct1, text1 = _text_partition(c1)
    struct2, text2 = _text_partition(c2)
    assert struct1 == struct2
    assert text1["main_content"] != text2["main_content"]


def test_refined_preserves_legacy_approval_callback_card():
    session = _make_session()
    session.active_interaction = InteractionState(
        interaction_id="appr-1",
        kind="approval",
        prompt="允许执行测试命令吗？",
        description="将运行只读检查。",
        options=[InteractionOption("允许一次", "once"), InteractionOption("拒绝", "deny")],
        callback_token="tok",
        requested_at=time.time(),
    )
    card = render_card(session, presentation="refined", interaction_mode="callback")
    assert "schema" not in card  # legacy 1.0 callback card intact
    assert card["header"]["template"] == "orange"
    assert inspect_card_limits(card).safe


def test_refined_config_layout_and_preview_integration():
    assert normalize_card_layout("REFINED") == "refined"
    cfg = {"layout": "refined"}
    normalize_card_config(cfg, path="card")
    assert cfg["layout"] == "refined"

    with pytest.raises(ValueError, match="card.layout must be default, task or refined"):
        normalize_card_config({"layout": "unknown"}, path="card")

    opts = card_render_options({"layout": "refined"})
    assert opts["presentation"] == "refined"

    report = explain_reading_config({"card": {"reading_preset": "task"}})
    preview = build_preview(report)
    for sample in preview["scenarios"]:
        assert "refined" in sample["cards"]
        assert inspect_card_limits(sample["cards"]["refined"]).safe
        result = render_card_result(
            _make_session(status="completed", answer_text="ok"),
            presentation="refined",
        )
        assert result.disposition == "card"
