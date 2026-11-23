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