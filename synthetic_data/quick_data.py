import json

test_queries = [
    {"id": "q1", "question": "I have severe stomach pain and vomiting", "golden_answers": [""]},
    {"id": "q2", "question": "My chest hurts and I'm having trouble breathing", "golden_answers": [""]},
    {"id": "q3", "question": "I cut my hand and it's bleeding a lot", "golden_answers": [""]},
    {"id": "q4", "question": "I have bad stomachache!", "golden_answers": [""]}
]

with open('dataset/er_symptoms/test.jsonl', 'w') as f:
    for query in test_queries:
        f.write(json.dumps(query) + '\n')