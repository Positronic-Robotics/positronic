# What a run records

The harness records each output of the outermost policy as `policy.<name>`. `Record(policy, keep=...)` runs
`policy` and drops the outputs that the user does not keep. It does not change the commands or the wake-up time
of a step.

## The default

`Record(policy)` keeps each output. For a selector such as `Dagger`, these are:

- `control.source` and the other `control.*` outputs.
- `base.<name>` and `manager.<name>`, the outputs of each source.
- `shadow.<source>.<channel><suffix>`, the commands of a source that did not drive.

`positronic/policy/DESIGN.md` gives the meaning of each output.

## Keep less

`keep` holds `fnmatch` patterns. A pattern names an output without the `policy.` prefix.

```python
Record(dagger)                                             # each output
Record(dagger, keep=('base.confidence', 'shadow.base.*'))  # one output of the base, and the shadow of the base
Record(dagger, keep=())                                    # only the control.* outputs
```

Put `Record` around the outermost policy, so that it also sees the outputs of each layer around the selector.

## What `Record` always keeps

`Record` always keeps each `control.*` output. A reader needs `control.source` to know which source drove a step.

## The static item

The static item `inference.policy.record.keep` holds the list of patterns. With it, a reader can tell a shadow
that the user dropped from a shadow that did not exist. A record without the shadow of a source does not let a
replay use the commands of that source.

## Example

[`examples/record.py`](../examples/record.py) keeps `base.confidence` and drops the shadow of the base:

```bash
uv run --locked python positronic/policy/examples/record.py
```

```
Step(commands={'joint': 0.0}, resume_at_ns=10, outputs={'control.source': 'base', 'base.confidence': 0.9})
Step(commands={'joint': 1.0}, resume_at_ns=10, outputs={'control.source': 'manager', 'base.confidence': 0.2})
```

`positronic/policy/examples/tests/test_record_example.py` runs it.
