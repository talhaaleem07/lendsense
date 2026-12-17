# LendSense Day 17 LangGraph Underwriting Workflow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	extract(extract)
	verify(verify)
	cannot_process(cannot_process)
	score(score)
	explain(explain)
	policy(policy)
	memo(memo)
	human_approval(human_approval)
	second_review(second_review)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> extract;
	cannot_process --> memo;
	explain --> policy;
	extract --> verify;
	human_approval -.-> finalize;
	human_approval -.-> second_review;
	memo --> human_approval;
	policy --> memo;
	score --> explain;
	second_review --> finalize;
	verify -.-> cannot_process;
	verify -.-> score;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
