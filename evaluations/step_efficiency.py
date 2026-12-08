import sys
from pathlib import Path
from uuid import uuid4


from agent.agent import agent
from evaluations.dataset import dataset
from evaluations.model import eval_model

from deepeval.metrics import TaskCompletionMetric, StepEfficiencyMetric
from deepeval.integrations.langchain import CallbackHandler


metrics =[StepEfficiencyMetric(threshold=0.8,model=eval_model,include_reason=True)]

for golden in dataset.evals_iterator(metrics=metrics):
    response=agent.invoke(
        {"messages":[{"role":"user","content":golden.input}]},
        config={"configurable":{"thread_id":str(uuid4())},
        "callbacks":[CallbackHandler()]}
    )