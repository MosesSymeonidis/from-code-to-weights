"""Export a lossless Python syntax tree and a static call graph per executable.

The export preserves the original implementation syntax, including its inputs and
branches. DOT edges show calls present in source. Array shapes and tensor data
dependencies remain dynamic and are defined by the original runtime.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def encode(node):
    if isinstance(node, ast.AST):
        return {'node': type(node).__name__, 'fields': {k: encode(v) for k,v in ast.iter_fields(node)},
                'locations': {k: getattr(node,k) for k in node._attributes if hasattr(node,k)}}
    if isinstance(node,list):
        return [encode(n) for n in node]
    if node is Ellipsis:
        return {'literal': '...'}
    return node


def decode(node):
    if isinstance(node,list):
        return [decode(n) for n in node]
    if isinstance(node,dict):
        if node == {'literal': '...'}:
            return Ellipsis
        result = getattr(ast,node['node'])(**{k: decode(v) for k,v in node['fields'].items()})
        for name,value in node['locations'].items():
            setattr(result,name,value)
        return result
    return node


def graph(tree):
    edges = set()
    for function in ast.walk(tree):
        if not isinstance(function,(ast.FunctionDef,ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(function):
            if isinstance(call,ast.Call):
                if isinstance(call.func,ast.Name):
                    edges.add((function.name,call.func.id))
                elif isinstance(call.func,ast.Attribute):
                    edges.add((function.name,call.func.attr))
    yield 'digraph calls {'
    for left,right in sorted(edges):
        yield f'  {json.dumps(left)} -> {json.dumps(right)};'
    yield '}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    registry = json.loads((ROOT / 'circuits/registry.json').read_text())
    for source in sorted({record['implementation'] for record in registry.values()}):
        raw = (ROOT / source).read_bytes()
        original = ast.parse(raw,filename=source)
        syntax = encode(original)
        restored = decode(json.loads(json.dumps(syntax)))
        if ast.dump(original,include_attributes=True) != ast.dump(restored,include_attributes=True):
            raise ValueError(f'Syntax round trip changed {source}')
        if compile(raw,source,'exec') != compile(restored,source,'exec'):
            raise ValueError(f'Compilation differs for {source}')
        prefix = args.destination / source.replace('/','_')
        prefix.with_suffix('.json').write_text(json.dumps(dict(source=source,
            sha256=hashlib.sha256(raw).hexdigest(),syntax=syntax),separators=(',',':'))+'\n')
        prefix.with_suffix('.dot').write_text('\n'.join(graph(original))+'\n')
        print(f'{source}: syntax and compiled code matched')


if __name__=='__main__':
    main()
