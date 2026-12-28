# A metric for folders without sampled documents

## Why we need it

Our main question is what LLM evidence brings to folder ranking when most folders have no digitized documents. In
each sample, only 562 of the 1,336 folders (42%) have sampled documents, and about half of each topic's relevant
folders (46%) have none.

nDCG@5 tells us how good a ranking is, but not **which** relevant folders it found: those with sampled documents or
those without. A higher nDCG@5 can even hide fewer relevant folders without documents. Two examples from the T runs:

- On ALLFL Embeddings, the folder text grounded in the folder's own documents (`go`) has a higher nDCG@5 than the
  text from the model's knowledge alone (`g-`): 0.338 vs 0.268. But `go` finds slightly *fewer* relevant folders
  without documents; its whole gain is in folders that have them.
- The document-only run (`W.TOFS.-.-`) reaches 0.228 without ever returning a folder without documents, because it
  can't by construction.

So nDCG@5 alone can't tell whether a technique helps to find the folders that have no documents, which is the
point of the main question.

## Suggestion: split nDCG@5 into the part that comes from folders with and without documents

For each topic and sample, a relevant folder is *unseen* if none of its documents is in that sample and *seen*
otherwise. The DCG@5 sum is split by that label, and both parts are divided by the usual ideal DCG@5:

```text
nDCG@5 = nDCG@5-unseen + nDCG@5-seen
nDCG@5-unseen = (DCG@5 counting only unseen relevant folders) / IDCG@5
```

It is computed per sample (seed) and averaged, as nDCG@5 already is.

Why this form:

- It adds up exactly to the official metric, so every result can be read as "of this nDCG@5, this much comes from
  folders without documents".
- It keeps the relevance grades (1 and 3).
- It is defined for every topic, including the few that have no unseen relevant folder in a sample (their unseen part
  is 0).
- It should always be reported next to nDCG@5, because a run could find more unseen folders by losing seen ones.

Example (T runs):

| Run                                  | nDCG@5 = unseen + seen |
| ------------------------------------ | ---------------------- |
| ALLFL Embeddings, plain labels (`--`) | 0.159 = 0.103 + 0.056  |
| ALLFL Embeddings, `g-`               | 0.268 = 0.163 + 0.105  |
| ALLFL Embeddings, `go`               | 0.338 = 0.155 + 0.183  |
| `W.TOFS.-.-`, `g-`                   | 0.228 = 0.000 + 0.228  |
| `W.TOFS.s---2.c`, `g-`               | 0.284 = 0.084 + 0.200  |

The best possible unseen part (an oracle that ranks the unseen relevant folders first) is 0.636 on average.

## Open question

Does this metric make sense to you, or would you suggest a different form? For example, something simpler such as a
recall or a success rate over the unseen relevant folders, or ignoring the relevance grades.
