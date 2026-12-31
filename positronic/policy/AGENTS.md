# Policy documentation

Before editing or reviewing [DESIGN.md](DESIGN.md), read its introduction, scope comment and
section headings, even if the diff touches only one paragraph. Apply the repository's
[document-scope rule](../../CODE_RULES.md#document-scope) to each addition:

**What shared guarantee or design decision would a processor author miss without this text?**

Keep the shared contract and its rationale in `DESIGN.md`. A public field alone does not warrant
a section. Link to the relevant guide where readers need the details:

- [PROCESSORS.md](PROCESSORS.md): processor behavior, configuration, examples and recorded outputs.
- [Codec guide](codecs/README.md): data transformations and codec usage.
- Driver or signal documentation: domain-specific contracts, such as [pose frames](../drivers/roboarm/README.md).
- [Processor execution roadmap](docs/processor-execution.md): proposed execution changes and open questions.

During review, flag material that belongs elsewhere even when it is technically correct.
