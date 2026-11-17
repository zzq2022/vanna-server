# Domain Docs

Engineering skills should read the domain documentation before exploring this repository.

## Before exploring

- Read `GLOSSARY.md` at the repository root when it exists.
- Read ADRs under `docs/adr/` that touch the area being changed.
- If these files do not exist, proceed without creating them just for setup.

## Layout

This is a single-context repository:

```
/
├── GLOSSARY.md
├── docs/adr/
└── src/
```

## Vocabulary

Use terms defined in `GLOSSARY.md` for domain concepts. If a needed term is missing, add it only when the concept is actually resolved. If a proposed change conflicts with an ADR, call out the conflict explicitly.
