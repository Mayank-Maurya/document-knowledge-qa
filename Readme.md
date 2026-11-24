1. we have built document parsing using docling, which gives structured document.

```mermaid
flowchart LR
    A["PDF, Images, Word, Excel, PowerPoint"] --> B["Parser (Docling + OCR)"]
    B --> C["Document (Markdown text + pages)"]
```

Output (Markdown made by Docling):

```markdown
# Services Agreement

1. Definitions
    - 1.1. Agreement means this contract.
2. Termination
    - 2.1. The notice period is 60 days.

| Band | Rate |
| - | - |
| Up to 375,000 | 0% |
| Above 375,000 | 9% |
```

2. chunk the document based on headings, paragraphs and tables

```mermaid
flowchart LR
    A["Document (Markdown text + pages)"] --> B["Split into blocks"]
    B --> C["Heading: update the heading path"]
    B --> D["Paragraphs: group up to 1,000 characters, same page"]
    B --> E["Table: groups of whole rows, header kept"]
    C --> F["Chunks (exact text + heading + page)"]
    D --> F
    E --> F
```

Output (chunks of the document above):

```text
chunk 0 | page 1 | heading: Services Agreement
1. Definitions
    - 1.1. Agreement means this contract.
2. Termination
    - 2.1. The notice period is 60 days.

chunk 1 | page 1 | heading: Services Agreement | table header: | Band | Rate |
| Up to 375,000 | 0% |
| Above 375,000 | 9% |
```
