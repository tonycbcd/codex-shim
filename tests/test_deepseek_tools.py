import json

import pytest

from codex_shim.deepseek_tools import CodexTools


def lite():
    return {'type': 'additional_tools', 'role': 'developer', 'tools': [
        {'type': 'namespace', 'name': 'functions', 'tools': [
            {'name': 'exec', 'type': 'custom', 'format': {'type': 'text'}},
            {'name': 'wait', 'type': 'function', 'parameters': {'type': 'object'}},
            {'name': 'apply_patch', 'type': 'custom'}]}]}


def test_lite_exec_sse_and_replay():
    bridge = CodexTools()
    body = bridge.prepare({'input': [lite(), {'role': 'user', 'content': 'hello'}]})
    assert [t['type'] for t in body['tools']] == ['function', 'function', 'custom']
    assert body['tools'][0]['parameters']['required'] == ['input']
    assert body['input'] == [{'role': 'user', 'content': 'hello'}]
    raw = 'text("测试")\ntext(`\\`)'
    args = json.dumps({'input': raw})
    call = dict(type='function_call', name='exec', id='fc_1', call_id='call_1', arguments=args)
    def event(kind, index=1, **fields):
        return bridge.event(dict(type='response.' + kind, output_index=index, **fields))
    added = event('output_item.added', item=dict(call, arguments=''))['item']
    assert added['input'] == '' and added['namespace'] == 'functions'
    assert event('function_call_arguments.delta', index=2, delta='{}')['delta'] == '{}'
    for chunk in args:
        assert event('function_call_arguments.delta', delta=chunk) is None
    done = event('function_call_arguments.done', arguments=args)
    assert done['type'] == 'response.custom_tool_call_input.done' and done['input'] == raw
    converted = event('output_item.done', item=call)['item']
    assert converted == dict(added, input=raw)
    assert converted['type'] == 'custom_tool_call' and converted['call_id'] == 'call_1'
    response = {'output': [call]}
    assert bridge.response(response) == event('completed', response=response)['response'] == {'output': [converted]}
    replay = CodexTools().prepare({'input': [lite(), converted, dict(
        type='custom_tool_call_output', call_id='call_1', output='ok')]})['input']
    assert json.loads(replay[0]['arguments']) == {'input': raw}
    assert replay[1] == dict(type='function_call_output', call_id='call_1', output='ok')


def test_never_execute_text_or_undeclared_calls():
    bridge = CodexTools()
    bridge.prepare({'input': [dict(lite(), role='user')]})
    response = {'output': [dict(type='function_call', name='exec', arguments='{}')]}
    assert bridge.response(response) == response
    bridge.prepare({'input': [lite()]})
    text = dict(type='response.output_text.delta', delta='<｜｜DSML｜｜ invoke name="exec">')
    assert bridge.event(text) == text
    with pytest.raises(ValueError):
        bridge.response(response)
    with pytest.raises(ValueError):
        CodexTools().prepare({'tools': [{'type': 'function', 'name': 'exec'}], 'input': [lite()]})


def test_lite_additional_tools_update_keeps_first_position_and_latest_definition():
    bridge = CodexTools()
    update = {'type': 'additional_tools', 'role': 'developer', 'tools': [
        {'type': 'namespace', 'name': 'functions', 'tools': [
            {'name': 'exec', 'type': 'custom', 'description': 'updated exec'}]}]}
    body = bridge.prepare({'input': [lite(), update, {'role': 'user', 'content': 'hello'}]})
    assert [tool['name'] for tool in body['tools']] == ['exec', 'wait', 'apply_patch']
    assert body['tools'][0]['description'] == (
        'updated exec\nPass the raw tool input as the input string. '
        'Use native function calls, never DSML text.')
    assert body['tools'][1:] == lite()['tools'][0]['tools'][1:]
    assert body['input'] == [{'role': 'user', 'content': 'hello'}]
    assert bridge.custom == {'exec': 'functions'}


def test_lite_duplicate_callable_within_additional_tools_item_still_fails():
    item = {'type': 'additional_tools', 'role': 'developer', 'tools': [
        {'type': 'function', 'name': 'exec'},
        {'type': 'namespace', 'name': 'functions', 'tools': [
            {'type': 'custom', 'name': 'exec'}]}]}
    with pytest.raises(ValueError, match='Duplicate function name'):
        CodexTools().prepare({'input': [item]})


def test_lite_overwritten_custom_declaration_does_not_pollute_mapping():
    bridge = CodexTools()
    update = {'type': 'additional_tools', 'role': 'developer', 'tools': [
        {'type': 'namespace', 'name': 'functions', 'tools': [
            {'type': 'function', 'name': 'exec', 'parameters': {'type': 'object'}}]}]}
    body = bridge.prepare({'input': [lite(), update]})
    assert body['tools'][0] == {
        'type': 'function', 'name': 'exec', 'parameters': {'type': 'object'}}
    assert bridge.custom == {}
