# Who drives

A selector tells each source which source drove the last step. A base can then see that a person took over, and see
the hand back.

Each source observes the key `control.last_source` (`control.CONTROL_LAST_SOURCE`). Its value is the name of the
source that drove the last step: the `control.source` of that step. After a step that mixes two sources, the value is
`mix`. The key is absent on the first step. The selector adds the key to the observation and does not record it.

| Step | `control.source` of the step | Each source observes `control.last_source` |
|------|------------------------------|--------------------------------------------|
| 1    | `base`                       | absent                                     |
| 2    | `manager`                    | `base`                                     |
| 3    | `manager`                    | `manager`                                  |
| 4    | `base`                       | `manager`                                  |

All sources see the same value, because the loop calls each source before the rule picks. A helper and a driver
observe the same key.

Read the key with `obs.get(CONTROL_LAST_SOURCE)`:
[`examples/who_drives.py`](../examples/who_drives.py) is a base that prints it on each step.

```
uv run --locked python positronic/policy/examples/who_drives.py
```

## A remote source

A remote source gives the key to the client stack that its server declares.

- An observation codec, such as `SelectObservationFields` or a vendor codec, keeps only the fields that it names. The
  key does not reach the server.
- A stack of pass-through codecs only, such as `ChangesOnly` or `PackFields` with no `encode_layout`, keeps every
  field. The key goes to the server as a string.
- A server that runs its observation codec on the server gets every field from the client, the key too. Its codec
  drops the key if the codec names its fields. A server that reads every field gets the key.
