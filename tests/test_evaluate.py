from rag.evaluate import check_thresholds, keyword_coverage, load_cases, rank_of_source


def test_rank_of_source():
    assert rank_of_source(['a.md', 'b.md', 'c.md'], 'b.md') == 2
    assert rank_of_source(['a.md'], 'z.md') is None


def test_keyword_coverage():
    assert keyword_coverage('Moves the alias to a new version', ['alias', 'version']) == 1.0
    assert keyword_coverage('Nothing relevant', ['alias', 'version']) == 0.0
    assert keyword_coverage('anything', []) == 1.0


def test_load_cases_handles_unanswerable_rows(tmp_path):
    csv_file = tmp_path / 'q.csv'
    csv_file.write_text(
        'question,expected_source,expected_keywords\n'
        'How does it work?,guide.md,alias|version\n'
        'Capital of Australia?,,\n'
    )
    cases = load_cases(csv_file)
    assert cases[0].answerable
    assert cases[0].keywords == ['alias', 'version']
    assert not cases[1].answerable


def test_check_thresholds_reports_only_real_failures():
    metrics = {'hit_rate': 0.7, 'mrr': 0.9, 'refusal_rate': None}
    failures = check_thresholds(
        metrics, {'hit_rate': 0.8, 'mrr': 0.6, 'refusal_rate': 0.5}
    )
    assert len(failures) == 1
    assert 'hit_rate' in failures[0]
