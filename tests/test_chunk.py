from chunk import chunk_by_section, chunk_text, remove_filler

def test_chunks_overlap():
    words = [f"w{number}" for number in range(500)]
    chunks = chunk_text(" ".join(words), size=200, overlap=40)
    assert len(chunks) == 3
    assert chunks[0].split()[-40:] == chunks[1].split()[:40]

def test_filler_is_removed():
    text = "Hotels\nCoding\nGL Code COGS: 5080\nLimit is $300"
    assert remove_filler(text) == "Hotels\nLimit is $300"

def test_heading_is_repeated_when_a_section_is_split():
    line = "This policy sentence has exactly eight words here."
    text = "Sick Time\n" + "\n".join([line] * 30)
    chunks = chunk_by_section(text)
    assert len(chunks) > 1
    assert all(chunk.startswith("Sick Time") for chunk in chunks)