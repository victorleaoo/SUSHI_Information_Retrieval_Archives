"""Step 4: the reflection prompt GEPA uses to propose new instructions (decision 7).

GEPA's default prompt asks the reflection model to put "all niche and domain specific factual
information" from the examples into the new instruction, which pulls it toward the training
topics. This prompt keeps GEPA's structure but asks instead for a strategy that generalizes to
unseen information needs: no SNC codes, no wording copied from the topics or folder labels, no
rules that only fit the examples. It is a request to the reflection model, not a filter: every
candidate GEPA finds stays eligible, and the best on validation is kept.
"""
from gepa.strategies.instruction_proposal import InstructionProposalSignature

PROMPT_TEMPLATE = """I provided an assistant with the following instructions to perform a task for me:
```
<curr_param>
```

The following are examples of different task inputs provided to the assistant along with the assistant's response for each of them, and some feedback on how the assistant's response could be better:
```
<side_info>
```

Your task is to write a new instruction for the assistant.

Read the inputs carefully and identify the input format and infer a detailed description of the task I wish to solve with the assistant.

Read all the assistant responses and the corresponding feedback, and work out the general search strategy that would have helped. The new instruction will be used on information needs that you have not seen, so it must generalize:
- State strategies for searching an archive of this kind: how its records were filed, how a request maps to filing subjects, which kinds of terms help retrieval. Do not write rules that only fit the particular requests in these examples.
- Do not write subject codes (such as "POL 23-9"). The collection context and, when there is one, the code list reach the assistant as inputs, so the instruction does not need to repeat them.
- Do not copy wording from these information needs or from the folder descriptions in the feedback. Describe what they have in common in your own words.
- Naming kinds of entities, or entities known from general historical knowledge, is fine.

Provide the new instruction within ``` blocks."""


def make_proposer(reflection_lm):
    """A GEPA instruction_proposer that sends PROMPT_TEMPLATE to reflection_lm."""
    def call_lm(prompt):
        out = reflection_lm(prompt)[0]
        return out["text"] if isinstance(out, dict) else out

    def propose(candidate, reflective_dataset, components_to_update):
        return {name: InstructionProposalSignature.run(
                    lm=call_lm,
                    input_dict={"current_instruction_doc": candidate[name],
                                "dataset_with_feedback": reflective_dataset[name],
                                "prompt_template": PROMPT_TEMPLATE})["new_instruction"]
                for name in components_to_update}

    return propose
