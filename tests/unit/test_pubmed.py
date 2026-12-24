"""PubMed connector against a fake service. The records are made up."""

import time
from typing import Any

import httpx2 as httpx
import pytest

from nexus.connectors.pubmed import (
    LICENCE,
    TABLE_NAME,
    PubMedQuery,
    fetch,
)
from nexus.core.errors import ToolUnavailableError

SEARCH = {"esearchresult": {"count": "137", "idlist": ["9000001", "9000002", "9000003"]}}
ARTICLES = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle><MedlineCitation>
    <PMID Version="1">9000001</PMID>
    <Article>
      <Journal><Title>Fictional Journal of Testing</Title>
        <JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue></Journal>
      <ArticleTitle>A title with <i>markup</i> inside it</ArticleTitle>
      <Abstract>
        <AbstractText Label="BACKGROUND">The first part.</AbstractText>
        <AbstractText Label="RESULTS">The second part.</AbstractText>
      </Abstract>
      <AuthorList>
        <Author><LastName>Able</LastName><ForeName>Alice</ForeName><Initials>A</Initials></Author>
        <Author><CollectiveName>A Study Group</CollectiveName></Author>
      </AuthorList>
      <ELocationID EIdType="doi">10.0000/test.1</ELocationID>
    </Article>
    <KeywordList><Keyword>first keyword</Keyword><Keyword>second</Keyword></KeywordList>
    <MeshHeadingList>
      <MeshHeading>
        <DescriptorName UI="D000001" MajorTopicYN="N">Invented Subject</DescriptorName>
        <QualifierName UI="Q000001" MajorTopicYN="Y">made up</QualifierName>
      </MeshHeading>
      <MeshHeading>
        <DescriptorName UI="D000002" MajorTopicYN="Y">Another Subject</DescriptorName>
      </MeshHeading>
      <MeshHeading>
        <DescriptorName UI="D000003" MajorTopicYN="N">A Mentioned Subject</DescriptorName>
      </MeshHeading>
    </MeshHeadingList>
  </MedlineCitation></PubmedArticle>
  <PubmedArticle><MedlineCitation>
    <PMID Version="1">9000002</PMID>
    <Article>
      <Journal><Title>Another Fictional Journal</Title>
        <JournalIssue><PubDate><MedlineDate>2019 Spring</MedlineDate></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>A second title</ArticleTitle>
    </Article>
  </MedlineCitation>
    <PubmedData><ArticleIdList>
      <ArticleId IdType="doi">10.0000/test.2</ArticleId>
    </ArticleIdList></PubmedData>
  </PubmedArticle>
  <PubmedArticle><MedlineCitation>
    <Article><ArticleTitle>A record with no identifier</ArticleTitle>
      <Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal>
    </Article>
  </MedlineCitation></PubmedArticle>
</PubmedArticleSet>
"""


def service(
    seen: list[httpx.Request], *, search: dict[str, Any] | None = None, xml: str = ARTICLES
) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=search if search is not None else SEARCH)
        return httpx.Response(200, text=xml)

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_records_are_parsed_as_the_repository_returned_them() -> None:
    seen: list[httpx.Request] = []
    with service(seen) as client:
        result = fetch(PubMedQuery(term="example query"), client)
    table = result.table
    # The record with no identifier is dropped rather than guessed at.
    assert list(table["record_id"]) == ["9000001", "9000002"]
    assert result.total_found == 137
    first = table.iloc[0]
    assert first["title"] == "A title with markup inside it"
    assert first["abstract"] == "BACKGROUND: The first part. RESULTS: The second part."
    assert first["authors"] == "Able A; A Study Group"
    assert first["author_full_names"] == "Able, Alice; A Study Group"
    assert first["doi"] == "10.0000/test.1"
    assert first["keywords"] == "first keyword; second"
    # Every heading is kept; a heading is major when the descriptor or one of its qualifiers
    # is marked so, which is how MEDLINE says what a paper is about rather than what it cites.
    assert first["mesh_terms"] == "Invented Subject; Another Subject; A Mentioned Subject"
    assert first["mesh_major_terms"] == "Invented Subject; Another Subject"
    # A record with no headings gets empty columns rather than a missing one.
    assert table.iloc[1]["mesh_terms"] == ""
    assert first["url"] == "https://pubmed.ncbi.nlm.nih.gov/9000001/"
    # A medline date such as "2019 Spring" still gives a year, and a DOI can sit in either place.
    assert table.iloc[1]["year"] == "2019"
    assert table.iloc[1]["doi"] == "10.0000/test.2"


def one_record(*, date: str, location: str = "", identifiers: str = "") -> str:
    """A record laid out as PubMed's DTD has it, citing one paper that has a DOI."""
    return f"""<PubmedArticleSet><PubmedArticle>
      <MedlineCitation><PMID Version="1">9000009</PMID><Article>
        <Journal><JournalIssue><PubDate>{date}</PubDate></JournalIssue></Journal>
        <ArticleTitle>A title</ArticleTitle>{location}
      </Article></MedlineCitation>
      <PubmedData>
        <ArticleIdList><ArticleId IdType="pubmed">9000009</ArticleId>{identifiers}</ArticleIdList>
        <ReferenceList><Reference><Citation>A cited paper</Citation><ArticleIdList>
          <ArticleId IdType="doi">10.0000/cited</ArticleId>
        </ArticleIdList></Reference></ReferenceList>
      </PubmedData>
    </PubmedArticle></PubmedArticleSet>"""


def test_a_cited_papers_doi_is_not_taken_for_the_records_own() -> None:
    with service([], xml=one_record(date="<Year>2020</Year>")) as client:
        table = fetch(PubMedQuery(term="example query"), client).table
    assert table.iloc[0]["doi"] == ""


def test_a_doi_marked_invalid_is_passed_over() -> None:
    xml = one_record(
        date="<Year>2020</Year>",
        location='<ELocationID EIdType="doi" ValidYN="N">10.0000/wrong</ELocationID>',
        identifiers='<ArticleId IdType="doi">10.0000/right</ArticleId>',
    )
    with service([], xml=xml) as client:
        table = fetch(PubMedQuery(term="example query"), client).table
    assert table.iloc[0]["doi"] == "10.0000/right"


@pytest.mark.parametrize(
    ("written", "year"),
    [("Spring 2019", "2019"), ("1998 Dec-1999 Jan", "1998"), ("2019-2020", "2019")],
)
def test_a_year_is_found_anywhere_in_a_medline_date(written: str, year: str) -> None:
    xml = one_record(date=f"<MedlineDate>{written}</MedlineDate>")
    with service([], xml=xml) as client:
        table = fetch(PubMedQuery(term="example query"), client).table
    assert table.iloc[0]["year"] == year


BOOK = """<PubmedArticleSet><PubmedBookArticle>
  <BookDocument><PMID Version="1">9000010</PMID>
    <ArticleIdList><ArticleId IdType="bookaccession">NBK0</ArticleId></ArticleIdList>
    <Book><BookTitle book="test">A Fictional Handbook<sup>®</sup></BookTitle>
      <PubDate><Year>1993</Year></PubDate>
      <AuthorList Type="editors"><Author><LastName>Editor</LastName><Initials>E</Initials></Author>
      </AuthorList></Book>
    {title}
    <AuthorList Type="authors"><Author><LastName>Writer</LastName><Initials>W</Initials></Author>
    </AuthorList>
    <Abstract><AbstractText Label="SUMMARY">Wrapped at
      a fixed width.</AbstractText></Abstract>
    {date}
    <ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.0000/cited</ArticleId>
    </ArticleIdList></Reference></ReferenceList>
  </BookDocument>
</PubmedBookArticle></PubmedArticleSet>"""


def test_a_book_chapter_is_kept_with_its_own_authors_and_date() -> None:
    xml = BOOK.format(
        title="<ArticleTitle>A chapter</ArticleTitle>",
        date="<ContributionDate><Year>2015</Year></ContributionDate>",
    )
    with service([], xml=xml) as client:
        row = fetch(PubMedQuery(term="example query"), client).table.iloc[0]
    assert row["record_id"] == "9000010"
    assert row["title"] == "A chapter"
    assert row["journal"] == "A Fictional Handbook®"
    assert row["year"] == "2015"
    assert row["authors"] == "Writer W"
    assert row["doi"] == ""
    assert row["abstract"] == "SUMMARY: Wrapped at a fixed width."


def test_a_whole_book_takes_the_books_title_and_date() -> None:
    with service([], xml=BOOK.format(title="", date="")) as client:
        row = fetch(PubMedQuery(term="example query"), client).table.iloc[0]
    assert row["title"] == "A Fictional Handbook®"
    assert row["year"] == "1993"


def test_records_left_out_are_counted() -> None:
    with service([]) as client:
        result = fetch(PubMedQuery(term="example query"), client)
    # Three identifiers were listed and one record had no identifier of its own.
    assert result.skipped == 1
    assert "1 more were listed by the search but left out" in result.manifest.description


def test_what_pubmed_ignored_in_the_query_is_reported() -> None:
    search = {
        "esearchresult": {
            **SEARCH["esearchresult"],
            "errorlist": {"phrasesnotfound": ["zzz"], "fieldsnotfound": []},
            "warninglist": {"phrasesignored": [], "outputmessages": ["AND"]},
        }
    }
    with service([], search=search) as client:
        result = fetch(PubMedQuery(term="example query"), client)
    assert result.notices == ("phrasesnotfound: zzz", "AND")
    assert "PubMed said of the query: phrasesnotfound: zzz; AND." in result.manifest.description


def test_an_error_answered_with_http_200_is_still_an_error() -> None:
    with (
        service([], search={"esearchresult": {"ERROR": "Search Backend failed"}}) as client,
        pytest.raises(ToolUnavailableError, match="Search Backend failed"),
    ):
        fetch(PubMedQuery(term="example query"), client)
    with (
        service([], xml="<eFetchResult><ERROR>No identifiers</ERROR></eFetchResult>") as client,
        pytest.raises(ToolUnavailableError, match="refused the fetch: No identifiers"),
    ):
        fetch(PubMedQuery(term="example query"), client)


def test_a_rate_limited_request_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    pauses: list[float] = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    answers = [httpx.Response(429), httpx.Response(200, json=SEARCH), httpx.Response(503)]

    def handle(request: httpx.Request) -> httpx.Response:
        return answers.pop(0) if answers else httpx.Response(200, text=ARTICLES)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        assert len(fetch(PubMedQuery(term="example query"), client).table) == 2
    assert len(pauses) == 2


def test_more_records_than_pubmed_will_list_cannot_be_asked_for() -> None:
    with pytest.raises(ValueError, match="9999"):
        PubMedQuery(term="example query", max_records=10_000)


def test_an_api_key_is_kept_out_of_errors_and_logs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _: None)

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    with (
        caplog.at_level("INFO"),
        httpx.Client(transport=httpx.MockTransport(refuse)) as client,
        pytest.raises(ToolUnavailableError, match="HTTP 429") as raised,
    ):
        fetch(PubMedQuery(term="example query", api_key="secret-key"), client)
    assert "secret-key" not in str(raised.value)
    assert raised.value.__cause__ is None
    assert "secret-key" not in caplog.text


def test_the_manifest_records_the_query_and_the_terms() -> None:
    with service([]) as client:
        result = fetch(PubMedQuery(term="example query", dataset_id="pubmed-example"), client)
    manifest = result.manifest
    assert manifest.source.repository == "PubMed"
    assert manifest.source.accession == "example query"
    assert manifest.access.license_or_terms == LICENCE
    assert "must not be redistributed" in manifest.access.license_or_terms
    assert manifest.study.sample_count == 2
    assert [file.name for file in manifest.files] == [TABLE_NAME]
    assert "2 of 137 matching records" in manifest.description


def test_no_personal_detail_is_sent_to_the_repository() -> None:
    seen: list[httpx.Request] = []
    with service(seen) as client:
        fetch(PubMedQuery(term="example query"), client)
    for request in seen:
        parameters = dict(request.url.params)
        assert parameters["tool"] == "nexus-bioai"
        assert "email" not in parameters
        assert "api_key" not in parameters
        assert "@" not in str(request.url)


def test_an_api_key_is_passed_when_one_is_given() -> None:
    seen: list[httpx.Request] = []
    with service(seen) as client:
        fetch(PubMedQuery(term="example query", api_key="secret-key"), client)
    assert all(request.url.params["api_key"] == "secret-key" for request in seen)


def test_requests_are_spaced_out_between_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """More identifiers than one batch holds must not be fetched in one burst."""
    pauses: list[float] = []
    monkeypatch.setattr(time, "sleep", pauses.append)
    monkeypatch.setattr("nexus.connectors.pubmed._BATCH", 1)
    with service([]) as client:
        fetch(PubMedQuery(term="example query"), client)
    # Three identifiers in batches of one: two pauses, between the batches.
    assert len(pauses) == 2
    assert all(pause > 0 for pause in pauses)


def test_a_refused_request_is_reported_as_the_tool_being_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    with (
        httpx.Client(transport=httpx.MockTransport(refuse)) as client,
        pytest.raises(ToolUnavailableError, match="could not be reached"),
    ):
        fetch(PubMedQuery(term="example query"), client)


def test_a_network_error_is_reported_as_the_tool_being_unavailable() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    with (
        httpx.Client(transport=httpx.MockTransport(fail)) as client,
        pytest.raises(ToolUnavailableError, match="no route to host"),
    ):
        fetch(PubMedQuery(term="example query"), client)


def test_an_empty_result_is_an_error_not_an_empty_corpus() -> None:
    with (
        service([], search={"esearchresult": {"count": "0", "idlist": []}}) as client,
        pytest.raises(ToolUnavailableError, match="no usable record"),
    ):
        fetch(PubMedQuery(term="nothing matches this"), client)


def test_unreadable_responses_are_errors() -> None:
    with (
        service([], search={"unexpected": "shape"}) as client,
        pytest.raises(ToolUnavailableError, match="search result"),
    ):
        fetch(PubMedQuery(term="example query"), client)
    with (
        service([], xml="<PubmedArticleSet><broken>") as client,
        pytest.raises(ToolUnavailableError, match="could not be parsed"),
    ):
        fetch(PubMedQuery(term="example query"), client)


def test_the_written_table_can_be_validated(tmp_path: object) -> None:
    from pathlib import Path

    from nexus.datasets.records import check_records

    directory = Path(str(tmp_path))
    with service([]) as client:
        result = fetch(PubMedQuery(term="example query"), client)
    result.write(directory)
    check = check_records(result.manifest, {TABLE_NAME: directory / TABLE_NAME})
    assert check.errors == []
    assert check.data is not None
    assert [record.record_id for record in check.data] == ["9000001", "9000002"]


ORCID_ARTICLES = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle><MedlineCitation>
    <PMID Version="1">9000011</PMID>
    <Article>
      <Journal><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
      <ArticleTitle>A title</ArticleTitle>
      <AuthorList>
        <Author>
          <LastName>Able</LastName><ForeName>Alice</ForeName><Initials>A</Initials>
          <Identifier Source="ORCID">https://orcid.org/0000-0002-1825-0097</Identifier>
        </Author>
        <Author>
          <LastName>Baker</LastName><ForeName>Ben</ForeName><Initials>B</Initials>
          <Identifier Source="ORCID">0000000218250098</Identifier>
        </Author>
        <Author><LastName>Clark</LastName><ForeName>Cara</ForeName><Initials>C</Initials></Author>
        <Author>
          <LastName>Dunn</LastName><ForeName>Dee</ForeName><Initials>D</Initials>
          <Identifier Source="ResearcherID">H-1234-2011</Identifier>
          <Identifier Source="ORCID">not an orcid</Identifier>
        </Author>
      </AuthorList>
    </Article>
  </MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


def test_an_orcid_is_read_however_the_record_writes_it() -> None:
    seen: list[httpx.Request] = []
    with service(seen, search={"esearchresult": {"count": "1", "idlist": ["9000011"]}},
                 xml=ORCID_ARTICLES) as client:  # fmt: skip
        table = fetch(PubMedQuery(term="example query"), client).table
    # A URL and a run of sixteen digits both become the canonical form; an id that is not one,
    # and an identifier from another registry, leave the author with none.
    assert table.iloc[0]["author_orcids"] == "0000-0002-1825-0097; 0000-0002-1825-0098; ; "
    assert table.iloc[0]["author_full_names"] == "Able, Alice; Baker, Ben; Clark, Cara; Dunn, Dee"


def test_a_corpus_where_nobody_gave_an_orcid_has_an_empty_column() -> None:
    """Rather than a row of separators standing in for four people who gave nothing."""
    seen: list[httpx.Request] = []
    with service(seen) as client:
        table = fetch(PubMedQuery(term="example query"), client).table
    assert list(table["author_orcids"]) == ["", ""]


BOOK_WITHOUT_AN_ARTICLE = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedBookArticle><BookDocument>
    <PMID Version="1">9000012</PMID>
    <Book><BookTitle>A Book</BookTitle><PubDate><Year>2022</Year></PubDate></Book>
  </BookDocument></PubmedBookArticle>
</PubmedArticleSet>"""


def test_a_book_record_fills_every_column_rather_than_leaving_cells_out() -> None:
    """A book goes through another branch of the parser. Were it to leave a key out, pandas would
    write that cell to the dataset file as the text 'nan'."""
    seen: list[httpx.Request] = []
    with service(seen, search={"esearchresult": {"count": "1", "idlist": ["9000012"]}},
                 xml=BOOK_WITHOUT_AN_ARTICLE) as client:  # fmt: skip
        table = fetch(PubMedQuery(term="example query"), client).table
    assert "nan" not in set(table.iloc[0].astype(str))
    assert table.iloc[0]["authors"] == ""
