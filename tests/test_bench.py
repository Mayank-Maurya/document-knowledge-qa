from eval.bench import cited_files


def test_cited_files_are_the_documents_of_the_cited_passages_and_queries_once_each():
    trace = {"documents": {"d1": "lease.pdf", "d2": "ledger.xlsx", "d3": "nda.md"},
             "chunks": {"d1-0": {"doc_id": "d1"}, "d1-4": {"doc_id": "d1"}, "d2-sql-ab12": {"doc_id": "d2"},
                        "d3-1": {"doc_id": "d3"}},          # shown to the writer, not cited
             "citations": {"P1": "d1-4", "P2": "d2-sql-ab12", "P3": "d1-0"}}
    assert cited_files(trace) == ["lease.pdf", "ledger.xlsx"]
