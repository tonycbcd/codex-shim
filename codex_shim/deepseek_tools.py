"""Bridge Codex Responses Lite declarations to DeepSeek's native function API."""
import json


class CodexTools:
    def __init__(self):
        self.custom = {}
        self.active = set()

    def prepare(self, body):
        items = body.get('input')
        tools = list(body.get('tools') or [])
        history = []
        updates = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get('type') == 'additional_tools':
                    if item.get('role') == 'developer':
                        updates.append(item['tools'])
                else:
                    history.append(item)
        merged = []
        positions = {}
        base_names = set()
        for tool, ns in self._flatten(tools):
            name = self._callable_name(tool)
            if name:
                if name in base_names:
                    raise ValueError('Duplicate function name')
                base_names.add(name)
                positions[name] = len(merged)
            merged.append((tool, ns))
        for tools in updates:
            seen = set()
            for tool, ns in self._flatten(tools):
                name = self._callable_name(tool)
                if name:
                    if name in seen or name in base_names:
                        raise ValueError('Duplicate function name')
                    seen.add(name)
                    if name in positions:
                        merged[positions[name]] = (tool, ns)
                        continue
                    positions[name] = len(merged)
                merged.append((tool, ns))
        normalized = []
        for tool, ns in merged:
            name = tool.get('name')
            if tool.get('type') == 'custom' and name in ('exec', 'wait'):
                self.custom[name] = ns
                tool = {'type': 'function', 'name': name,
                        'description': tool.get('description', '') + '\nPass the raw tool input as the input string. Use native function calls, never DSML text.',
                        'parameters': {'type': 'object', 'properties': {'input': {'type': 'string'}},
                                       'required': ['input'], 'additionalProperties': False}}
            normalized.append(tool)
        result = dict(body)
        if normalized or 'tools' in body:
            result['tools'] = normalized
        if isinstance(items, list):
            result['input'] = self._history(history)
        choice = result.get('tool_choice')
        if isinstance(choice, dict) and choice.get('type') == 'custom' and choice.get('name') in self.custom:
            result['tool_choice'] = {'type': 'function', 'name': choice['name']}
        return result

    @staticmethod
    def _callable_name(tool):
        name = tool.get('name')
        return name if name and tool.get('type') in ('custom', 'function') else None

    @staticmethod
    def _flatten(tools):
        flat = []
        for tool in tools:
            if tool.get('type') == 'namespace' and tool.get('name') == 'functions':
                flat.extend((member, 'functions') for member in tool['tools'])
            else:
                flat.append((tool, None))
        return flat

    def _history(self, items):
        calls = set()
        history = []
        for item in items:
            if isinstance(item, dict):
                kind = item.get('type')
                if (kind == 'custom_tool_call' and item.get('name') in self.custom
                        and item.get('namespace') in (None, 'functions')):
                    calls.add(item['call_id'])
                    item = {'type': 'function_call', 'call_id': item['call_id'], 'name': item['name'],
                            'arguments': json.dumps({'input': item['input']}, ensure_ascii=False)}
                elif kind == 'custom_tool_call_output' and item.get('call_id') in calls:
                    item = {'type': 'function_call_output', 'call_id': item['call_id'], 'output': item['output']}
            history.append(item)
        return history

    @staticmethod
    def _input(arguments):
        data = json.loads(arguments)
        if not isinstance(data, dict) or set(data) != {'input'} or not isinstance(data['input'], str):
            raise ValueError('Invalid custom input')
        return data['input']

    def _item(self, item, added=False):
        name = item.get('name')
        if (item.get('type') != 'function_call' or name not in self.custom
                or item.get('namespace') not in (None, 'functions')):
            return item
        converted = dict(item, type='custom_tool_call')
        args = converted.pop('arguments', '')
        converted['input'] = '' if added else self._input(args)
        if self.custom[name]:
            converted['namespace'] = self.custom[name]
        return converted

    def response(self, response):
        if self.custom and isinstance(response.get('output'), list):
            return dict(response, output=[self._item(i) for i in response['output']])
        return response

    def event(self, event):
        if not self.custom:
            return event
        kind = event.get('type')
        index = event.get('output_index')
        if kind in ('response.output_item.added', 'response.output_item.done'):
            added = kind.endswith('.added')
            item = self._item(event['item'], added)
            if added and item is not event['item']:
                self.active.add(index)
            if not added:
                self.active.discard(index)
            return dict(event, item=item)
        if index in self.active:
            # JSON escapes may span chunks. Decode only complete, structured arguments.
            if kind == 'response.function_call_arguments.delta':
                return None
            if kind == 'response.function_call_arguments.done':
                event = dict(event, type='response.custom_tool_call_input.done')
                event['input'] = self._input(event.pop('arguments'))
        if isinstance(event.get('response'), dict):
            return dict(event, response=self.response(event['response']))
        return event
