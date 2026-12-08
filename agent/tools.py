from langchain.tools import tool
from agent.data import users_data 
from dotenv import load_dotenv
import logging
from agent.objects import PurchaseItem
from datetime import date, datetime

load_dotenv()

@tool
def get_user_purchase_history(user: str) -> dict:
    """this tool takes the user username and return a dict of the user purchase history if the user exist
    """
    logging.info(f"using get_user_purchase_hoistory tool on user: {user}")
    if users_data.get(user):
        return users_data[user]
    return {"status": "there was no username found"}

@tool
def calculate_right_refund(user:str, items:list[PurchaseItem]) -> str:
    """this tool takes a list of item to be returned and the username and
    will return how much the refund is worth"""

    logging.info(f"using calculate_right_refund tool to get user's: {user} refund")

    if users_data.get(user):
        today = date.today()
        total_refund = 0
        eligible_items = []
        ineligible_items = []

        for item in items:
            item_data = users_data[user].get(item.name)
            if not item_data:
                ineligible_items.append(f"{item.name} (not found in purchase history)")
                continue

            purchase_date = datetime.strptime(item_data["date"], "%Y-%m-%d").date()
            days_since_purchase = (today - purchase_date).days
            if 0 <= days_since_purchase <= 30:
                total_refund += item_data["price"]
                eligible_items.append(item.name)
            elif days_since_purchase < 0:
                ineligible_items.append(f"{item.name} (purchase date is in the future)")
            else:
                ineligible_items.append(
                    f"{item.name} (purchased {days_since_purchase} days ago, outside 30-day policy)"
                )

        if ineligible_items:
            return (
                f"the value of the refund is {total_refund} "
                f"(eligible: {eligible_items}; ineligible: {', '.join(ineligible_items)})"
            )
        return f"the value of the refund is {total_refund}"

    return {"status": "there was no username found"}

@tool
def issue_refund_ticket(user: str, refund_amount: int) -> str:
    """this tool will send the ticket to right team to return the refund"""

    logging.info(f"using issue_refund_ticket for user: {user}")

    return f"a refund ticket has been generated successfully with the amount: {refund_amount}"

@tool
def get_today_date() -> str:
    """return today's date in YYYY-MM-DD format
    this tool takes no argument"""
    logging.info(f"using the date tool")
    return date.today().isoformat()
book = PurchaseItem(name="book")
pen  = PurchaseItem(name="pen")

#print(get_user_purchase_history.invoke("user123")) 
#print(issue_refund_ticket.invoke( {"user" :"user123","refund_amount": 30}))
#print(get_today_date.invoke("user123"))  