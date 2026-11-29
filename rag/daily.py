"""Daily challenge: 10 quiz questions per day, the same for everyone, one attempt per name.

The questions are generated once per day in a background thread and saved to
data/daily/<day>.json. Answers are checked here, so the browser never gets the
correct option before it has answered.
"""

import datetime
import json
import threading

from rag.corpus import ROOT
from rag.quiz import daily_quiz

DAILY_DIR = ROOT / "data" / "daily"
POINTS = 100


def today():
    return datetime.date.today().isoformat()


class DailyChallenge:
    def __init__(self, retriever):
        self.retriever = retriever
        self.cache = {}
        self.error = None
        self.generating = threading.Lock()
        self.answers_lock = threading.Lock()

    def questions(self, day):
        """The day's questions, or None while they are still being generated."""
        if day in self.cache:
            return self.cache[day]
        path = DAILY_DIR / f"{day}.json"
        if path.exists():
            self.cache[day] = json.loads(path.read_text(encoding="utf-8"))
            return self.cache[day]
        if self.generating.acquire(blocking=False):
            threading.Thread(target=self._generate, args=(day,), daemon=True).start()
        return None

    def _generate(self, day):
        try:
            questions = daily_quiz(self.retriever, day)
            DAILY_DIR.mkdir(parents=True, exist_ok=True)
            (DAILY_DIR / f"{day}.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
            self.cache[day] = questions
            self.error = None
        except Exception as error:  # e.g. language model not running; the next request tries again
            self.error = str(error)
        finally:
            self.generating.release()

    def _load_answers(self, day):
        path = DAILY_DIR / f"{day}-answers.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save_answers(self, day, answers):
        DAILY_DIR.mkdir(parents=True, exist_ok=True)
        (DAILY_DIR / f"{day}-answers.json").write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _result(question, chosen):
        return {"chosen": chosen, "answer": question["answer"], "correct": chosen == question["answer"],
                "source": question["source"]}

    def public(self, day, name):
        """Questions without their answers, plus the results this name already has."""
        questions = self.questions(day)
        if questions is None:
            return {"ready": False, "day": day, "error": self.error}
        with self.answers_lock:
            mine = self._load_answers(day).get(name, {}) if name else {}
        return {
            "ready": True,
            "day": day,
            "questions": [{"question": q["question"], "options": q["options"]} for q in questions],
            "answered": {i: self._result(questions[int(i)], c) for i, c in mine.items()},
        }

    def answer(self, day, name, index, choice):
        """Only the first answer to each question counts."""
        questions = self.questions(day)
        if questions is None or not 0 <= index < len(questions):
            raise ValueError("No such question in today's challenge.")
        with self.answers_lock:
            answers = self._load_answers(day)
            mine = answers.setdefault(name, {})
            if str(index) not in mine:
                mine[str(index)] = choice
                self._save_answers(day, answers)
            chosen = mine[str(index)]
        return self._result(questions[index], chosen)

    def leaderboard(self, day):
        questions = self.cache.get(day)
        if not questions:
            return []
        with self.answers_lock:
            answers = self._load_answers(day)
        rows = [
            {"name": name, "score": POINTS * sum(questions[int(i)]["answer"] == c for i, c in mine.items()),
             "answered": len(mine)}
            for name, mine in answers.items()
        ]
        rows.sort(key=lambda row: (-row["score"], row["answered"]))
        return rows
