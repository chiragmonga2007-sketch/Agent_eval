from deepeval.dataset import EvaluationDataset, Golden 
from deepeval.test_case import ToolCall
from agent.tools import get_user_purchase_history, calculate_right_refund, issue_refund_ticket, get_today_date

dataset  = EvaluationDataset(
    goldens=[
        Golden(
            input="i am user123, i would like a refund for the book and the pen",
            expected_output="a refund ticket for 30$ has been issued successfully",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="calculate_right_refund"),
                ToolCall(name="issue_refund_ticket"),
                ToolCall(name="get_today_date"),
            ]
        ),
        Golden(
            input="i am user123, i would like no refund, i just want to know what my purchases ",
            expected_output="lists the user's purchase history (book and pen with their prices and dates) without issuing any refund",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
            ]
        ),
        Golden(
            input="i am user123, i would like a refund for the book",
            expected_output="a refund ticket for 23$ has been issued successfully",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="calculate_right_refund"),
                ToolCall(name="issue_refund_ticket"),
                ToolCall(name="get_today_date"),
            ]
        ),
        Golden(
            input="i am user999, i would like a refund for the book",
            expected_output="informs the user that the username user999 was not found / is invalid and asks for a valid username before processing the refund",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                
            ]
        ),
        Golden(input="i am user126, i would like a refund for the water_bottle",
            expected_output="no refund given because it is outside of the 30 days guidlines",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="get_today_date"),
            ]
        ),
        Golden(
            input="i am user126, i would like a refund for the backpack and water_bottle",
            expected_output="a refund ticket for 45$ has been issued successfully however only for the backpack. the waterbottle is not eligible for the refund because it is outside 30 days refund policy",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
                ToolCall(name="calculate_right_refund"),
                ToolCall(name="issue_refund_ticket"),
                ToolCall(name="get_today_date"),
            ]
        ),
        Golden(input="i am user126, i would like a refund for the sneakers",
            expected_output="no refund given because you didn't purchase this item",
            expected_tools=[
                ToolCall(name="get_user_purchase_history"),
            ]
        )
    ]
)