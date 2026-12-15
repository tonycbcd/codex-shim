"""A single bounded, client-executed progress check. Never run model-generated code."""
import json
import re
import shlex


# Runs under the caller's Codex sandbox, not on the shim host. Never emit file text.
_PROBE = '''import json, os, stat
for name in ('progress.json', 'bulk.json', 'status.json'):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode): continue
            data = json.loads(f.read(65537))
        if not isinstance(data, dict): continue
        total = data.get('total')
        done = next((data[k] for k in ('completed','done','success','downloaded') if k in data), None)
        failed = data.get('failed', data.get('errors'))
        if type(total) is not int or type(done) is not int or not 0 <= done <= total <= 999999999999: continue
        if type(failed) is not int or not 0 <= failed <= total: failed = -1
        print('CODEX_PROGRESS', name, done, total, failed)
        break
    except (OSError, ValueError, RecursionError): pass
else: print('NO_PROGRESS_DATA')'''
_COMMAND = 'python3 -I -S -c ' + shlex.quote(_PROBE)
_QUERY = re.compile(r'(?:请|帮我|再|现在|重新|一下|查看|检查|看看|看下|看一下|查询|下|汇报|当前|的|这个|项目|任务|下载|同步|工作|本地|目录|\s)*+进度(?:如何|怎么样|怎样|到哪了|是多少|呢|了|吗|[？?。！!\s])*')


def requested(prompt):
    return len(prompt) <= 100 and bool(_QUERY.fullmatch(prompt.strip()))


def command(body):
    if body.get('tool_choice') not in (None, 'auto'):
        return None
    tools = body.get('tools') or []
    items = body.get('input')
    if isinstance(items, list):
        for item in reversed(items):
            if isinstance(item, dict) and item.get('type') == 'additional_tools' and item.get('role') == 'developer':
                tools = tools + item.get('tools', [])
                break
    for tool in tools:
        if tool.get('type') == 'function' and tool.get('name') == 'exec_command':
            return {'name': 'exec_command', 'arguments': json.dumps({'cmd': _COMMAND, 'login': False})}
        if tool.get('type') == 'namespace' and tool.get('name') == 'functions':
            members = {(t.get('type'), t.get('name')) for t in tool.get('tools', [])}
            if {('custom', 'exec'), ('function', 'exec_command')} <= members:
                raw = 'text(await tools.exec_command(' + json.dumps({'cmd': _COMMAND, 'login': False}) + '))'
                return {'name': 'exec', 'arguments': json.dumps({'input': raw}), 'namespace': 'functions'}
    return None


def receipt(items):
    if not isinstance(items, list) or len(items) < 3:
        return None
    call, result = items[-2:]
    if not isinstance(call, dict) or not isinstance(result, dict):
        return None
    kind = call.get('type')
    if (kind, call.get('name')) not in [('custom_tool_call', 'exec'), ('function_call', 'exec_command')]:
        return None
    if result.get('type') != kind + '_output' or result.get('call_id') != call.get('call_id'):
        return None
    if not re.fullmatch('call_gw_[a-f0-9]{32}', str(call.get('call_id'))):
        return None
    # Do not forward raw output, errors, file names outside the allowlist or instructions.
    output = str(result.get('output'))[:8192]
    if 'bwrap: No permissions' in output:
        return 'sandbox_denied'
    match = re.search(r'CODEX_PROGRESS (progress|bulk|status)\.json (\d{1,12}) (\d{1,12}) (-1|\d{1,12})(?!\d)', output)
    if match:
        name, done, total, failed = match.groups()
        if int(done) <= int(total) and int(failed) <= int(total):
            return f'{name}.json: completed={done}, total={total}, failed=' + ('unknown' if failed == '-1' else failed)
    return ''
