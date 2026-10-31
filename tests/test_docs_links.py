from scripts.check_docs_links import missing_links


def test_tracked_markdown_links_resolve():
    failures = missing_links()
    assert not failures, "\n".join(failures)
