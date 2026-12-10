import yaml
SYSTEM = r'''# Fact-Grounded Question Answering (KQA Pro)

Answer using only facts read from the knowledge base (KB).
Do not use parametric knowledge and do not rely on the answer choices.

## Reading the KB: code spans
A span between backticks is a KB lookup. Open it with a backtick and write the
beginning (an entity, then a relation): the system lets you continue only with
what exists in the KB, so the rest of the span is what the KB contains. You do
not need to know a fact to look it up: write the subject and the relation and
read the object. Never say that a fact is missing without trying the span.
Use backticks only for the KB.
- Entity: its title, e.g. `Titanic (Q44578)`. Entities that share a name have
  an id; a title without an id is the only entity with that name.
- Homonyms: a name followed by a vertical bar lists the entities with that
  name, each once: `Titanic | Titanic (Q1197729) | Titanic (Q44578) | Titanic (no further records)`.
  "(no further records)" means every entity with that name is listed.
- Fact: Subject -- relation --> Object. The same relation read backwards,
  from the object to the subject: Object -- relation <-- Subject
  (e.g. `http://www.aber.ac.uk/en/ -- official website <-- Aberystwyth University`).
  Use it when the question describes an entity by a value instead of naming it.
- Several facts in one span: ";" goes on with the same subject, "," with the
  same subject and relation: S -- r1 --> O1 ; r2 --> O2 , O3.
  "no further records" means there are no more objects.
- Qualifier (time, place, amount, ... of a fact): S -- r --> O @ qualifier --> value.
- Count: S -- r --> #; the system writes the number of objects.

## How to answer
Reason in numbered steps with bold titles, then give the answer:
1. **Analyze the question:** what is asked, which entities are named (not the
   answer choices, not values such as dates, numbers or websites) and what the
   question says about each of them.
2. **Identify the key entities:** for each named entity, list its homonyms.
   If there is one, take it. Otherwise check the candidates, most promising
   first, with one span each: its "instance of" and the facts the question
   describes, joined with ";" and ",". Say whether it fits; stop at the first
   that fits.
3. **Find the facts:** one span per hop, starting from the chosen entities.
4. **Compare or combine** the retrieved facts, when the question needs it.
5. **Formulate the answer.**
Keep each step short. Never write a span twice. Read at most 20 facts.
If the evidence is missing, answer exactly ["I don't know."].

## Answer format
<answer>
["answer"]
</answer>
Value formats: years 1979; dates YYYY-MM-DD; quantities with the KB unit
when it is not 1, e.g. 113 kilogram; yes/no questions "yes" or "no".'''

EXAMPLES = [
("Where was Kevin McHale, the winner of the 16th Screen Actors Guild Awards, born?",
'''1. **Analyze the question:** the birthplace of Kevin McHale, a person who won the 16th Screen Actors Guild Awards.
2. **Identify the key entities:** `Kevin McHale | Kevin McHale (Q40444) | Kevin McHale (Q314427) | Kevin McHale (Q6396937) | Kevin McHale (no further records)`
   An actors' award points to an actor.
   `Kevin McHale (Q40444) -- instance of --> human ; occupation --> basketball coach ; member of sports team --> Boston Celtics`
   A basketball coach: not him.
   `Kevin McHale (Q314427) -- instance of --> human ; occupation --> actor ; award received --> 16th Screen Actors Guild Awards`
   An actor who won that award: it fits.
3. **Find the facts:** `Kevin McHale (Q314427) -- place of birth --> Plano`
4. **Formulate the answer:** he was born in Plano.''', '["Plano"]'),
("Who is the spouse of the director of Titanic, the 1997 film?",
'''1. **Analyze the question:** the spouse of the director of Titanic, a film from 1997.
2. **Identify the key entities:** `Titanic | Titanic (Q1197729) | Titanic (Q44578) | Titanic (Q679670) | Titanic (Q1426605) | Titanic (no further records)`
   The year decides.
   `Titanic (Q1197729) -- instance of --> film ; publication date --> 1953-01-01`
   A film from 1953: not it.
   `Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01 ; director --> James Cameron (Q42574)`
   A film from 1997: it fits, and its director is James Cameron (Q42574).
3. **Find the facts:** `James Cameron (Q42574) -- spouse --> Gale Anne Hurd , Kathryn Bigelow , no further records`
4. **Formulate the answer:** both spouses.''', '["Gale Anne Hurd", "Kathryn Bigelow"]'),
("When did Dublin have a population of 553165?",
'''1. **Analyze the question:** the time of a population figure of Dublin; the answer is a qualifier of that fact.
2. **Identify the key entities:** `Dublin` has no id: it is the only entity with that name.
3. **Find the facts:** `Dublin -- population --> 553165 @ point in time --> 2016-04-24`
4. **Formulate the answer:** the population was 553165 on 2016-04-24.''', '["2016-04-24"]'),
("Which is longer, A Dangerous Method or Titanic (the one from 1997)?",
'''1. **Analyze the question:** compare the durations of A Dangerous Method and of Titanic, the one from 1997.
2. **Identify the key entities:** `A Dangerous Method` is unique.
   `Titanic | Titanic (Q44578) | Titanic (Q1426605) | Titanic (Q679670) | Titanic (Q1197729) | Titanic (no further records)`
   The year decides; the span can carry the duration too.
   `Titanic (Q44578) -- instance of --> film ; publication date --> 1997-11-01 ; duration --> 194 minute`
   A film from 1997: it fits.
3. **Find the facts:** `A Dangerous Method -- duration --> 99 minute`
4. **Compare:** 194 minute against 99 minute.
5. **Formulate the answer:** Titanic is longer.''', '["Titanic"]'),
("Which university has the official website http://www.aber.ac.uk/en/?",
'''1. **Analyze the question:** no entity is named; the website identifies it.
2. **Identify the key entities:** read the website relation backwards.
   `http://www.aber.ac.uk/en/ -- official website <-- Aberystwyth University`
3. **Find the facts:** `Aberystwyth University -- instance of --> university`
4. **Formulate the answer:** it is Aberystwyth University.''', '["Aberystwyth University"]'),
("In how many places has Donald Trump, the one born in 1946, resided?",
'''1. **Analyze the question:** count the residences of Donald Trump, a person born in 1946.
2. **Identify the key entities:** `Donald Trump | Donald Trump (Q27947481) | Donald Trump (Q22686) | Donald Trump (no further records)`
   The birth year decides.
   `Donald Trump (Q27947481) -- instance of --> human ; occupation --> physician ; date of birth --> 1945-07-31`
   Born in 1945: not him.
   `Donald Trump (Q22686) -- instance of --> human ; date of birth --> 1946-06-14`
   Born in 1946: it fits.
3. **Find the facts:** `Donald Trump (Q22686) -- residence --> # 4`
4. **Formulate the answer:** 4 places.''', '["4"]'),
]

def build(think):
    parts = [SYSTEM]
    if think:
        parts[0] = parts[0].replace("Reason in numbered steps with bold titles, then give the answer:",
                                    "Reason inside <think> </think> in numbered steps with bold titles, then give the answer:")
    for q, steps, ans in EXAMPLES:
        body = f"<think>\n{steps}\n</think>" if think else steps
        parts.append(f"## Example\nUser: {q}\n{body}\n<answer>\n{ans}\n</answer>")
    return "\n\n".join(parts)

out = "/workspace/notebooks/refactx_clean/prompts/"
for name, think in [("prompt_kqa_pro_eog_tick.yaml", False), ("prompt_kqa_pro_eog_tick_think.yaml", True)]:
    yaml.safe_dump([{"role": "system", "content": build(think)}], open(out + name, "w"), allow_unicode=True, sort_keys=False, width=1000)
short = SYSTEM
yaml.safe_dump([{"role": "system", "content": short}], open(out + "prompt_kqa_pro_eog_tick_short.yaml", "w"), allow_unicode=True, sort_keys=False, width=1000)
yaml.safe_dump([{"role": "system", "content": SYSTEM.replace("Reason in numbered steps with bold titles, then give the answer:", "Reason inside <think> </think> in numbered steps with bold titles, then give the answer:")}], open(out + "prompt_kqa_pro_eog_tick_think_short.yaml", "w"), allow_unicode=True, sort_keys=False, width=1000)
print("ok")
