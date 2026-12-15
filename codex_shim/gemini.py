"""Keep Google's opaque tool signatures out of Codex messages and logs."""
import uuid
from collections import OrderedDict


class GeminiCalls:
    def __init__(self):
        self.calls = OrderedDict()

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
        for message in messages:
            for call in message.get('tool_calls') or []:
                entry = self.calls.get(call.get('id'))
                if entry and entry[0] == model:
                    call['id'] = entry[1]
                    call['extra_content'] = {'google': {'thought_signature': entry[2]}}
            entry = self.calls.get(message.get('tool_call_id'))
            if entry and entry[0] == model:
                message['tool_call_id'] = entry[1]
