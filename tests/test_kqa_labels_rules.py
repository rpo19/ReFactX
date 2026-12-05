from refactx.rules import derive_inverse, name_literal_shadows, select_inverse
from utils.prep_kqa_pro import display_names


def test_descriptive_labels_disambiguate_homonyms():
    kb = {
        "concepts": {"C1": {"name": "film"}, "C2": {"name": "human"}, "C3": {"name": "written work"}},
        "entities": {
            "Q1": {"name": "Carrie", "instanceOf": ["C1"],
                   "attributes": [{"key": "publication date", "value": {"type": "date", "value": "1976/11/3"}}]},
            "Q2": {"name": "Carrie", "instanceOf": ["C1"],
                   "attributes": [{"key": "publication date", "value": {"type": "date", "value": "2013/10/18"}}]},
            "Q3": {"name": "Carrie", "instanceOf": ["C3"]},
            "Q4": {"name": "Unique", "instanceOf": ["C2"]},
            "Q5": {"name": "Twin", "instanceOf": ["C1"]},
            "Q6": {"name": "Twin", "instanceOf": ["C1"]},
        },
    }
    names, _ = display_names(kb, "descriptive")
    assert names["Q1"] == "Carrie (1976 film)"
    assert names["Q2"] == "Carrie (2013 film)"
    assert names["Q3"] == "Carrie (written work)"
    assert names["Q4"] == "Unique"
    assert names["Q5"] == "Twin (Q5)" and names["Q6"] == "Twin (Q6)"  # nothing else separates them
    assert display_names(kb, "qid")[0]["Q3"] == "Carrie (Q3)"
    # dominant sense keeps the bare name (Q1 has 1 fact + type, Q3 only a type)
    prim, _ = display_names(kb, "descriptive", primary_ratio=1.5)
    assert prim["Q3"] == "Carrie (written work)" and prim["Q4"] == "Unique"
    assert prim["Q5"] == "Twin (Q5)"  # tie: no primary
    kb["entities"]["Q1"]["attributes"] *= 4
    prim, _ = display_names(kb, "descriptive", primary_ratio=1.5)
    assert prim["Q1"] == "Carrie" and prim["Q2"] == "Carrie (film)"


def test_name_literals_do_not_shadow_entities():
    triples = [
        ("Carrie (1976 film)", "title", "Carrie"),
        ("Carrie (2013 film)", "title", "Carrie"),
        ("Odd Film", "title", "Strange Title"),
        ("Morgan State University", "official website", "http://www.morgan.edu"),
        ("Skagit County", "capital", "Mount Vernon"),
        ("Mount Vernon", "population", "35219"),
    ] + [(f"E{i}", "official website", f"http://e{i}.org") for i in range(30)] \
      + [(f"F{i}", "title", f"F{i}") for i in range(30)]
    rule = {"max_avg_fanin": 2.0, "min_facts": 1, "exclude": [], "name": "is {relation} of"}
    chosen = select_inverse(triples, rule, "angle")
    name_rels, _ = name_literal_shadows(triples, "angle")
    assert "title" in name_rels and "official website" not in name_rels
    lines = derive_inverse(triples, chosen, set(), "angle", skip_name_literals=True)
    assert not any(line.startswith("<Carrie>") for line in lines)        # shadows Carrie (… film)
    assert "<Strange Title> <is title of> <Odd Film> ." in lines         # not an entity name: kept
    assert "<http://www.morgan.edu> <is official website of> <Morgan State University> ." in lines
    assert "<Mount Vernon> <is capital of> <Skagit County> ." in lines   # entity-valued: kept
    kept = derive_inverse(triples, chosen, set(), "angle", skip_name_literals=False)
    assert any(line.startswith("<Carrie>") for line in kept)
