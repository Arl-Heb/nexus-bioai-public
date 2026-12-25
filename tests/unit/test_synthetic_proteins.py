def test_a_spread_gives_the_family_members_different_lengths() -> None:
    from nexus.datasets.synthetic_proteins import SyntheticProteinConfig, generate_proteins

    def lengths(fasta: str) -> list[int]:
        return [len(block.split("\n", 1)[1].replace("\n", "")) for block in fasta.split(">")[1:]]

    flat = generate_proteins(SyntheticProteinConfig(dataset_id="spread-check"))
    spread = generate_proteins(SyntheticProteinConfig(dataset_id="spread-check", length_spread=25))
    assert set(lengths(flat.fasta)) == {150}
    assert len(set(lengths(spread.fasta))) > 5
    # A cohort asked for without a spread draws nothing extra, so it is byte for byte the one
    # every earlier run produced.
    assert flat.fasta == generate_proteins(SyntheticProteinConfig(dataset_id="spread-check")).fasta
    assert (
        spread.fasta
        == generate_proteins(
            SyntheticProteinConfig(dataset_id="spread-check", length_spread=25)
        ).fasta
    )
