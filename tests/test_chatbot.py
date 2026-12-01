from datetime import datetime, timedelta

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from parking_bot.chatbot import ParkingChatbot
from parking_bot.dynamic_db import ParkingDatabase


def _bot(assistant, llm=None):
    return ParkingChatbot(assistant.retriever, ParkingDatabase(), llm)


def _period(days=10):
    start = (datetime.now() + timedelta(days=days)).replace(hour=9, minute=0, second=0, microsecond=0)
    return f"{start:%Y-%m-%d %H:%M} to {start + timedelta(hours=8):%Y-%m-%d %H:%M}"


def test_answers_dynamic_questions_from_sql(assistant):
    bot = _bot(assistant)
    assert "4.00 EUR/hour" in bot.answer("How much does an EV space cost?").text
    assert "Sunday: 08:00-22:00" in bot.answer("When are you open on Sunday?").text
    assert "standard: 12 free of 40" in bot.answer("How many free spaces are there?").text


def test_answers_static_questions_with_sources(assistant):
    answer = _bot(assistant).answer("Which metro station is the closest?")
    assert "location" in answer.sources
    assert "Centrum" in answer.text


def test_reservation_dialogue_collects_all_fields(assistant):
    bot = _bot(assistant)
    turn = bot.handle("I want to book a parking space")
    assert (turn.stage, turn.awaiting_field) == ("collecting", "first_name")
    turn = bot.handle("Anna Nowak", turn.stage, turn.reservation, turn.awaiting_field)
    assert turn.awaiting_field == "car_number"
    turn = bot.handle("kr 777xy", turn.stage, turn.reservation, turn.awaiting_field)
    turn = bot.handle(_period(), turn.stage, turn.reservation, turn.awaiting_field)
    assert turn.stage == "confirming" and "KR 777XY" in turn.reply
    turn = bot.handle("yes", turn.stage, turn.reservation, turn.awaiting_field)
    assert turn.submit and turn.reservation["last_name"] == "Nowak"


def test_questions_during_collection_keep_reservation_state(assistant):
    bot = _bot(assistant)
    turn = bot.handle("I'd like to reserve a space")
    turn = bot.handle("Anna Nowak", turn.stage, turn.reservation, turn.awaiting_field)
    turn = bot.handle("What is the maximum vehicle height?", turn.stage, turn.reservation, turn.awaiting_field)
    assert turn.stage == "collecting" and turn.reservation["first_name"] == "Anna"
    assert "Back to your reservation" in turn.reply and "registration" in turn.reply


def test_invalid_values_are_rejected_and_cancel_resets(assistant):
    bot = _bot(assistant)
    turn = bot.handle("book a space", "info")
    turn = bot.handle("John Smith", turn.stage, turn.reservation, turn.awaiting_field)
    turn = bot.handle("2020-01-01 10:00 to 2020-01-01 12:00", turn.stage, turn.reservation, "start")
    assert "must start in the future" in turn.reply and turn.reservation["start"] is None
    turn = bot.handle("cancel", turn.stage, turn.reservation, turn.awaiting_field)
    assert turn.stage == "info" and turn.reservation is None


def test_full_parking_asks_for_another_period(assistant):
    bot = _bot(assistant)
    start = (datetime.now() + timedelta(days=3)).replace(hour=9, minute=0, second=0, microsecond=0)
    for _ in range(4):
        bot.db.book("accessible", start, start + timedelta(hours=8))
    turn = bot.handle("I want to book an accessible space")
    turn = bot.handle("Anna Nowak", turn.stage, turn.reservation, turn.awaiting_field)
    turn = bot.handle("WX 1234A", turn.stage, turn.reservation, turn.awaiting_field)
    period = f"{start:%Y-%m-%d %H:%M} to {start + timedelta(hours=8):%Y-%m-%d %H:%M}"
    turn = bot.handle(period, turn.stage, turn.reservation, turn.awaiting_field)
    assert turn.stage == "collecting" and "no free accessible spaces" in turn.reply


def test_llm_generates_answer_from_retrieved_context(assistant):
    llm = FakeListChatModel(responses=["The car park is next to the Central Station."])
    answer = _bot(assistant, llm).answer("Where is the car park?")
    assert answer.used_llm and answer.text == "The car park is next to the Central Station."
