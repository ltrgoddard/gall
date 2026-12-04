#!/usr/bin/env python3
"""Tool calls with long arguments: a whole-file write, an edit by old and
new string, and one shell command, at temperature 0 with reasoning off.
Prints per request the generated tokens, tokens/s, each call's name with
the length of each argument (BAD if the arguments are not JSON), and the
server's count of drafts and rows kept. MUST=1 sends tool_choice
"required".

usage: python3 tools/calls.py GALL MODEL [serve flags]"""
import json, os, socket, subprocess, sys, tempfile, threading, time
from http.client import HTTPConnection
from pathlib import Path

R = Path(__file__).resolve().parents[1]


def schema(**p):
    return {'type': 'object', 'required': [k for k in p if p[k]],
            'properties': {k: {'type': 'string'} for k in p}}


TOOLS = [{'type': 'function', 'function': {'name': n, 'description': d,
          'parameters': s}} for n, d, s in [
    ('read', 'Read a file.', schema(path=1)),
    ('edit', 'Replace old_string with new_string in a file.',
     schema(path=1, old_string=1, new_string=1)),
    ('write', 'Write a file.', schema(path=1, content=1)),
    ('bash', 'Run a shell command.', schema(command=1, description=0))]]
READ = [{'id': 'c1', 'type': 'function', 'function': {
    'name': 'read', 'arguments': '{"path":"src/alloc.rs"}'}}]


def after_read(ask):
    return [{'role': 'system', 'content': 'You are a coding agent. Use the'
             ' tools to read and change files.'},
            {'role': 'user', 'content': ask},
            {'role': 'assistant', 'content': '', 'tool_calls': READ},
            {'role': 'tool', 'tool_call_id': 'c1',
             'content': (R / 'src/alloc.rs').read_text()}]


CASES = [
    ('write', after_read('In src/alloc.rs, rename the function big to large.'
                         ' Read the file, then write the whole new file with'
                         ' the write tool.')),
    ('edit', after_read('In src/alloc.rs, make the threshold 2 MiB, not 1 MiB.'
                        ' Read the file, then use the edit tool.')),
    ('bash', [{'role': 'system', 'content': 'You are a coding agent.'},
              {'role': 'user', 'content': 'Count the lines of every Rust file'
               ' under src with one shell command.'}]),
]


def call(c):
    f = c['function']
    try:
        a = json.loads(f['arguments'])
        return f['name'] + ':' + ','.join(f'{k}={len(str(v))}' for k, v in a.items())
    except ValueError:
        return f['name'] + ':BAD'


def main(gall, model, *flags):
    with tempfile.TemporaryDirectory() as home, socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
        s.close()
        p = subprocess.Popen([gall, 'serve', model, '--port', str(port),
                              *flags], env=dict(os.environ, HOME=home),
                             stderr=subprocess.PIPE, text=True)
        log = []
        threading.Thread(target=lambda: log.extend(p.stderr), daemon=True).start()
        try:
            while socket.socket().connect_ex(('127.0.0.1', port)):
                time.sleep(0.05)
            for name, msgs in CASES:
                tools = [t for t in TOOLS if name == 'bash'
                         or t['function']['name'] in ('read', name)]
                q = {'model': 'm', 'messages': msgs, 'tools': tools,
                     'temperature': 0, 'max_tokens': 1500,
                     'reasoning_effort': 'none'}
                if os.environ.get('MUST'):
                    q['tool_choice'] = 'required'
                h = HTTPConnection('127.0.0.1', port, timeout=3600)
                h.request('POST', '/v1/chat/completions', json.dumps(q))
                r = json.loads(h.getresponse().read())
                m, t = r['choices'][0]['message'], r['timings']
                print(name, t['predicted_n'], 'tokens',
                      round(t['predicted_per_second'], 1), 't/s',
                      [call(c) for c in m.get('tool_calls', [])],
                      log[-1].split('t/s,')[-1].strip(), flush=True)
        finally:
            p.terminate()
            p.wait()


if __name__ == '__main__':
    main(*sys.argv[1:]) if len(sys.argv) > 2 else sys.exit(__doc__)
