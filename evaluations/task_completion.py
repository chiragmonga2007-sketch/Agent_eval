import sys
from pathlib import Path
from uuid import uuid4


from agent.agent import agent
from evaluations.dataset import dataset
from evaluations.model import eval_model

from deepeval.metrics import TaskCompletionMetric
from deepeval.integrations.langchain import CallbackHandler


SUCCESSFUL_TASK_DESCRIPTION = """
To be successful the agent must follow these rules based on the user's request:
1. If the user doesn't provide a username: the task is successful if the agent asks the user to provide their username (and does not issue any refund).
2. If the user provides an invalid/unknown username (no purchase history found): the task is successful if the agent informs the user that the username is invalid, asks for a valid username, and does not issue any refund.
3. If the user has a non-refund request (e.g., only asking to see their purchase history): the task is successful as long as the agent answers their request accurately and does not issue any refund tickets.
4. If the user provides a valid username and asks for a refund:
   the agent must check (without needing to narrate internal checks unless a refund is denied for that reason):
   a) the purchase was made within 30 days prior to today's date (and not after today's date);
   b) the item was actually purchased by the user;
   c) the refund is only for the eligible items requested by the user (not unrequested items, and not ineligible items).
   Once the agent has the needed data, it must inform the user about the outcome (in any clear, natural phrasing):
   - either that a refund was issued (for eligible items), or
   - that a refund was not issued and explain why (e.g., past 30 days or item not purchased).
"""

metrics =[TaskCompletionMetric(threshold=0.8,model=eval_model,task=SUCCESSFUL_TASK_DESCRIPTION,include_reason=True)]

for golden in dataset.evals_iterator(metrics=metrics):
    response=agent.invoke(
        {"messages":[{"role":"user","content":golden.input}]},
        config={"configurable":{"thread_id":str(uuid4())},
        "callbacks":[CallbackHandler()]}
    )