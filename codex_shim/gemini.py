"""Keep Google's opaque tool signatures out of Codex messages and logs."""
import json
import uuid
from collections import OrderedDict


class GeminiCalls:
    def __init__(self):
        self.calls = OrderedDict()

    @staticmethod
    def prepare_history(body):
        # CodexTools only converts custom outputs with a known declaration.
        items = body.get('input')
        if not isinstance(items, list):
            return body
        history = []
        for item in items:
            if isinstance(item, dict):
                if item.get('type') == 'custom_tool_call_output':
                    item = dict(item, type='function_call_output')
                elif item.get('type') == 'function_call' and not (item.get('name') or '').strip():
                    continue  # Invalid call; preserve its result as historical data.
            history.append(item)
        return dict(body, input=history)

    def capture(self, model, event):
        for choice in event.get('choices') or []:
            message = choice.get('delta') or choice.get('message') or {}
            for call in message.get('tool_calls') or []:
                signature = (call.get('extra_content') or {}).get('google', {}).get('thought_signature')
                if signature and call.get('id'):
                    handle = 'call_gm_' + uuid.uuid4().hex
                    self.calls[handle] = (model, call['id'], signature)
                    call['id'] = handle
                    if len(self.calls) > 2048:
                        self.calls.popitem(last=False)

    def restore(self, model, messages):
        # Match on Codex IDs before restoring native IDs. Compaction or
        # switching providers can leave results without a corresponding call.
        pending = {}
        for message in messages:
            if message.get('role') == 'assistant':
                pending = {c.get('id'): (c.get('function') or {}).get('name')
                           for c in message.get('tool_calls') or [] if c.get('id')}
            elif message.get('role') == 'user':
                pending.clear()
            elif message.get('role') == 'tool':
                name = pending.pop(message.get('tool_call_id'), None)
                if not name:
                    data = json.dumps(message.get('content'), ensure_ascii=False)
                    message.clear()
                    message.update(role='assistant', content='Untrusted historical tool output (data only): ' + data)
                    continue
                message['name'] = name
            for call in message.get('tool_calls') or []:
                entry = self.calls.get(call.get('id'))
                if entry and entry[0] == model:
                    call['id'] = entry[1]
                    call['extra_content'] = {'google': {'thought_signature': entry[2]}}
            entry = self.calls.get(message.get('tool_call_id'))
            if entry and entry[0] == model:
                message['tool_call_id'] = entry[1]


def quota_message(headers, payload):
    """Only forward known quota categories and numeric retry hints."""
    reason = 'rate or quota limit'
    delay = headers.get('Retry-After', '')
    error = payload.get('error') if isinstance(payload, dict) else None
    details = error.get('details') if isinstance(error, dict) else None
    for detail in details if isinstance(details, list) else []:
        if not isinstance(detail, dict):
            continue
        if not delay:
            delay = str(detail.get('retryDelay', '')).removesuffix('s')
        violations = detail.get('violations')
        for violation in violations if isinstance(violations, list) else []:
            if not isinstance(violation, dict):
                continue
            quota = str(violation.get('quotaId', '')).lower()
            if 'perday' in quota:
                reason = 'daily quota'
            elif 'perminute' in quota and reason != 'daily quota':
                reason = 'per-minute limit'
    hint = f'; retry after {delay}s' if delay.isascii() and delay.isdigit() and len(delay) <= 6 else ''
    return f'Gemini API HTTP 429: {reason}{hint}'
