#!/usr/bin/env python3
"""Regression checks for feed fetching and link validation."""

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import fetch_and_summarize as harvest

from fetch_and_summarize import (
    MIN_REQUEST_GAP,
    is_rate_limited,
    looks_like_feed,
    safe_link,
    unwrap_article_url,
)


class SafeLinkTests(unittest.TestCase):
    def test_techcrunch_https(self):
        self.assertTrue(safe_link(
            "https://techcrunch.com/2026/09/16/example/",
            ["techcrunch.com"],
        ))

    def test_rundown_beehiiv_host(self):
        self.assertTrue(safe_link(
            "https://therundownai.beehiiv.com/p/zuck-sits-out-the-ai-slowdown",
            ["therundown.ai", "therundownai.beehiiv.com"],
        ))

    def test_rundown_canonical_host_still_ok(self):
        self.assertTrue(safe_link(
            "https://www.therundown.ai/p/example",
            ["therundown.ai", "therundownai.beehiiv.com"],
        ))

    def test_rejects_foreign_host(self):
        self.assertFalse(safe_link(
            "https://evil.example/phish",
            ["therundown.ai", "therundownai.beehiiv.com"],
        ))

    def test_rejects_http(self):
        self.assertFalse(safe_link("http://techcrunch.com/x", ["techcrunch.com"]))


class RundownSectionTests(unittest.TestCase):
    def split(self, body, link="https://therundownai.beehiiv.com/p/example"):
        return harvest.split_issue(
            {"link": link, "content": [{"value": body}]},
            "The Rundown AI", ["therundown.ai", "therundownai.beehiiv.com"])

    def test_news_with_why_it_matters_is_kept(self):
        stories = self.split("<h6>RESEARCH</h6><h4>New model</h4>"
                             "<p>The Rundown: Evidence. Why it matters: A limitation.</p>")
        self.assertEqual([s["title"] for s in stories], ["New model"])

    def test_editorial_teaching_does_not_need_why_it_matters(self):
        for category in ["AI TRAINING", "ROWAN\u2019S CORNER", "NATE'S NOTEBOOK"]:
            with self.subTest(category=category):
                stories = self.split(f"<h6>{category}</h6><h4>Practical lesson</h4>"
                                     "<p>Compare the formula with a known result.</p>")
                self.assertEqual(len(stories), 1)
                self.assertIn("known result", stories[0]["description"])
                self.assertEqual(stories[0]["section_heading"], category.replace("\u2019", "'"))

    def test_sponsors_are_excluded_even_with_why_it_matters(self):
        for category in ["TOGETHER WITH ACME", "PRESENTED BY ACME", "SPONSORED BY ACME"]:
            with self.subTest(category=category):
                self.assertEqual(self.split(f"<h6>{category}</h6><h4>Buy this</h4>"
                                            "<p>Why it matters: Register now.</p>"), [])

    def test_unknown_sections_are_not_treated_as_teaching(self):
        self.assertEqual(self.split("<h6>OTHER</h6><h4>Link roundup</h4>"
                                    "<p>Unclassified material.</p>"), [])

    def test_sections_do_not_leak_into_previous_story(self):
        stories = self.split("<h6>GOOGLE</h6><h4>News</h4>"
                             "<p>Why it matters: Supported detail.</p>"
                             "<h6>COMMUNITY</h6><p>Unrelated community text.</p>"
                             "<h3>Everything else</h3><p>Unrelated roundup.</p>")
        self.assertEqual(len(stories), 1)
        self.assertNotIn("Unrelated", stories[0]["description"])

    def test_unsafe_issue_link_is_rejected(self):
        self.assertEqual(self.split("<h6>AI TRAINING</h6><h4>Lesson</h4>"
                                    "<p>Useful text.</p>", "https://example.com/story"), [])


class UnwrapTests(unittest.TestCase):
    def test_bing_apiclick_extracts_venturebeat(self):
        wrapped = (
            "http://www.bing.com/news/apiclick.aspx?ref=FexRss&aid=&"
            "url=https%3a%2f%2fventurebeat.com%2ftechnology%2fclaude-docs"
            "&c=1"
        )
        self.assertEqual(
            unwrap_article_url(wrapped),
            "https://venturebeat.com/technology/claude-docs",
        )
        self.assertTrue(safe_link(unwrap_article_url(wrapped), ["venturebeat.com"]))

    def test_plain_url_unchanged(self):
        url = "https://venturebeat.com/ai/hello"
        self.assertEqual(unwrap_article_url(url), url)


class LooksLikeFeedTests(unittest.TestCase):
    def test_rss_ok(self):
        body = b'<?xml version="1.0"?><rss version="2.0"><channel></channel></rss>'
        self.assertTrue(looks_like_feed(body, "application/rss+xml; charset=UTF-8"))

    def test_html_challenge_rejected(self):
        body = b'<!DOCTYPE html><html lang="en"><head><title>Vercel Security Checkpoint</title>'
        self.assertFalse(looks_like_feed(body, "text/html; charset=utf-8"))


class FeedSelectionTests(unittest.TestCase):
    def test_venturebeat_skips_author_profiles_from_the_fallback(self):
        article = "https://venturebeat.com/orchestration/privacy-testing"
        profile = "https://venturebeat.com/author/divija-kota"
        entries = [(profile, "Divija Kota"), (article, "Privacy testing")]
        rss = ("<rss version='2.0'><channel>" + "".join(
            f"<item><title>{title}</title><link>{url}</link><description>Source.</description></item>"
            for url, title in entries
        ) + "</channel></rss>").encode()
        with patch.object(harvest, "download_feed", side_effect=[None, rss, None]):
            self.assertEqual([item["url"] for item in harvest.fetch_articles()], [article])


class LessonTests(unittest.TestCase):
    def test_row_deletion_names_the_selection_and_dataset(self):
        passage = "Delete every bank row that isn’t a payment to the utility. Start Gemini 4 Neon."
        for vague in ("Delete non‑utility rows, then ask Gemini 4 Neon for month‑by‑month usage table.",
                      "Remove rows from the bank CSV.", "Drop duplicate records from the file.",
                      "Remove non-utility payments from the payroll CSV."):
            with self.subTest(vague=vague), self.assertRaises(ValueError):
                harvest.validate_lesson({"passage": 1, "takeaway": vague}, [passage])
        clear = "Remove non-utility payments from the bank CSV."
        self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": clear}, [passage]),
                         (clear, 1))

    def test_reported_group_keeps_the_actor_and_scope(self):
        passage = ("Sierra co-founder Clay Bavor argued that despite the popular belief that "
                   "AI-powered CX companies are replacing humans in contact centers, "
                   "a majority of its customers are reassigning roles to existing employees.")
        draft = "Clay Bavor argued AI CX reassigns roles rather than replaces humans."
        with self.assertRaisesRegex(ValueError, "reported group claim"):
            harvest.validate_lesson({"passage": 1, "takeaway": draft}, [passage])
        short = "Clay Bavor argued a majority of Sierra customers reassign existing employees."
        self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": short}, [short]), (short, 1))

    def test_verification_step_names_the_evidence(self):
        passage = "Check two or three of those spots yourself before you rely on them."
        draft = "Check two or three identified spots yourself before trusting Gemini’s output."
        with self.assertRaisesRegex(ValueError, "surrounding context"):
            harvest.validate_lesson({"passage": 1, "takeaway": draft}, [passage])
        concrete = "Check flagged items against the bank payment rows."
        self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": concrete}, [concrete]),
                         (concrete, 1))

    def test_watch_lesson_must_stand_alone(self):
        vague = "Users can adjust the app’s access to this information in the watch’s settings."
        with self.assertRaisesRegex(ValueError, "surrounding context"):
            harvest.validate_lesson({"passage": 1, "takeaway": vague}, [vague])
        source = "Claude on Apple Watch can access the user's reminders, location, and calendar."
        lesson = "Claude on Apple Watch can access reminders, location, and calendar."
        self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": lesson}, [source]), (lesson, 1))

    def test_gpu_survey_keeps_sample_and_spending_category(self):
        source = ("Among 114 October respondents whose organizations reserve capacity, "
                  "31% said over a quarter of their AI compute spending went to unused capacity.")
        cases = [
            ("VentureBeat survey: 31% of organizations with reserved GPU capacity waste over a quarter of AI spend.",
             "survey sample"),
            ("31% of 114 respondents reported spending over a quarter of AI spending on unused capacity.",
             "spending category"),
        ]
        for lesson, reason in cases:
            with self.subTest(lesson=lesson), self.assertRaisesRegex(ValueError, reason):
                harvest.validate_lesson({"passage": 1, "takeaway": lesson}, [source])
        good = "31% of 114 respondents attributed over a quarter of AI compute spending to unused capacity."
        self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": good}, [source]), (good, 1))

    def test_preserves_attribution_and_survey_scope_from_preview(self):
        cases = [
            ("Jensen Huang contended that Nvidia had not sold restricted chips to customers "
             "it believed would divert them to China.",
             "Nvidia did not sell restricted chips to any customer believed to divert them to China.",
             "Jensen Huang contended Nvidia did not sell restricted chips to suspected diverters."),
            ("In the survey, 48% of respondents who named a platform they use in production selected Anthropic.",
             "Nearly half of surveyed production users chose Anthropic as their platform.",
             "48% of surveyed production platform respondents reported using Anthropic."),
            ("In the survey, 48% of respondents who named a platform they use in production selected Anthropic.",
             "48% of surveyed respondents reported using Anthropic as their primary platform.",
             "48% of surveyed production platform respondents reported using Anthropic."),
        ]
        for passage, rejected, accepted in cases:
            with self.subTest(rejected=rejected):
                with self.assertRaises(ValueError):
                    harvest.validate_lesson({"passage": 1, "takeaway": rejected}, [passage])
                self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": accepted}, [passage]),
                                 (accepted, 1))

    def test_rejects_an_unnamed_subject_and_a_dropped_subset(self):
        cases = [
            ("Divija Kota works on privacy evaluation practices for AI systems.",
             "She works on privacy evaluation practices for AI systems."),
            ("Vinod Vaikuntanathan called some of the online speculation wrong.",
             "Vinod Vaikuntanathan called the online speculation wrong."),
        ]
        for source, draft in cases:
            with self.subTest(draft=draft):
                self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": source}, [source]),
                                 (source, 1))
                with self.assertRaises(ValueError):
                    harvest.validate_lesson({"passage": 1, "takeaway": draft}, [source])

    def test_review_can_choose_specific_chemistry_and_google_policy_lessons(self):
        cases = [
            ("AI chemistry experiments",
             "Human chemists intervened to tweak the experimental plans.",
             "AI needs human input but can dramatically reduce labor effort.",
             "Human chemists revised the AI-designed chemistry experiment plans."),
            ("Google search policy",
             "Google is rolling out a separate control for Search activity used in AI training.",
             "Google will decouple search history from AI training data usage.",
             "Google is rolling out a separate opt-out for AI training on Search history."),
        ]
        articles = [{"source": "TechCrunch AI", "title": title, "description": source}
                    for title, source, _, _ in cases]
        replies = [completion(json.dumps({"status": "keep", "candidates": [
            {"passage": 1, "takeaway": generic}, {"passage": 1, "takeaway": specific},
        ]})) for _, _, generic, specific in cases]
        replies.append(completion('{"1":2,"2":2}'))
        with contextlib.redirect_stdout(io.StringIO()) as log, patch.object(
                harvest, "chat_complete", side_effect=replies) as request:
            self.assertEqual(harvest.summarize_all(None, articles), [case[-1] for case in cases])
        payload = json.loads(request.call_args.args[2][1]["content"])
        for index, (_, source, _, specific) in enumerate(cases, 1):
            self.assertEqual(payload[str(index)]["passages"]["1"], source)
            self.assertIn(specific, log.getvalue())
        self.assertIn('"passage_excerpt"', log.getvalue())

    def test_word_limit_and_invalid_status(self):
        for n in (1, 16):
            text = " ".join(["word"] * n)
            self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": text}, ["Source."]), (text, 1))
        with self.assertRaises(ValueError):
            harvest.validate_lesson({"passage": 1, "takeaway": "word " * 17}, ["Source."])
        for row in (None, {}, {"status": "skip", "reason": "unknown"},
                    {"status": "keep", "candidates": []}, {"status": "keep", "candidates": [0] * 4}):
            with self.assertRaises(ValueError):
                harvest.lesson_candidates(row, 1)

    def test_second_candidate_recovers_an_unsupported_identifier_and_context_reference(self):
        articles = [
            {"source": "TechCrunch AI", "title": "Sierra", "description": (
                "Sierra said pricing helped double revenue to $400 million. "
                "Sierra is also working on agent protocols with Meta, Stripe, and Walmart.")},
            {"source": "VentureBeat AI", "title": "ML model tests", "description": (
                "The teams that avoid it are not the ones with the fanciest models. "
                "Before any ship decision, ask for the leakage audit.")},
        ]
        expected = ["Sierra is developing agent protocols with Meta, Stripe, and Walmart.",
                    "Ask for a leakage audit before shipping an ML model."]
        drafts = ["Sierra said pricing helped double revenue to $400M.",
                  "The teams that avoid it are not the ones with the fanciest models."]
        replies = [completion(json.dumps({"status": "keep", "candidates": [
            {"passage": 1, "takeaway": draft}, {"passage": "2", "takeaway": good},
        ]})) for draft, good in zip(drafts, expected, strict=True)]
        replies.append(completion('{"1":1,"2":1}'))
        with patch.object(harvest, "chat_complete", side_effect=replies) as request:
            self.assertEqual(harvest.summarize_all(None, articles), expected)
            self.assertEqual(request.call_count, len(articles) + 1)

    def test_batch_review_can_reject_changed_actors_and_select_an_alternative(self):
        sierra = "Sierra is developing agent protocols with Meta, Stripe, and Walmart."
        gemini = "Ask Gemini for the PDF page and line or bank row behind each finding."
        articles = [
            {"source": "TechCrunch AI", "title": "Sierra", "description": sierra},
            {"source": "The Rundown AI", "title": "Gemini billing tutorial", "description": gemini},
        ]
        wrong = ["Stripe and Walmart are developing agent protocols without Sierra.",
                 "Gemini asks users to cite PDF pages and bank rows before using billing results."]
        replies = [completion(json.dumps({"status": "keep", "candidates": [
            {"passage": 1, "takeaway": bad}, {"passage": 1, "takeaway": good},
        ]})) for bad, good in zip(wrong, (sierra, gemini), strict=True)]
        replies.append(completion('{"1":2,"2":2}'))
        with patch.object(harvest, "chat_complete", side_effect=replies) as request:
            self.assertEqual(harvest.summarize_all(None, articles), [sierra, gemini])
        payload = json.loads(request.call_args.args[2][1]["content"])
        for index, evidence in enumerate((sierra, gemini), 1):
            self.assertEqual(payload[str(index)]["candidates"][0],
                             {"takeaway": wrong[index - 1], "passage": 1})
            self.assertEqual(payload[str(index)]["passages"], {"1": evidence})
        self.assertEqual(request.call_count, 3)

    def test_invalid_review_cannot_publish_unverified_drafts(self):
        articles = [{"source": "Example", "title": "Editorial", "editorial": True,
                     "description": "Evidence."}]
        for bad_review in ("invalid JSON", '{"1":true}', '{"1":2}', '{}', '{"2":1}'):
            with self.subTest(review=bad_review), patch.object(harvest, "chat_complete", side_effect=[
                    keep("Draft."), completion(bad_review)]):
                self.assertEqual(harvest.summarize_all(None, articles, headline_fallback=True),
                                 ["Headline: Editorial"])

    def test_training_lesson_uses_the_introduction_before_steps(self):
        intro = ("Use Gemini 4 Neon to compare electricity bills with bank payments "
                 "and find billing errors.")
        step = "Start a Gemini 4 Neon chat, set Thinking to High, attach files, request month-by-month table."
        article = {"source": "The Rundown AI", "title": "Test Gemini 4 Neon on finding billing errors",
                   "section_heading": "AI TRAINING",
                   "description": f"{intro} Step-by-step: {step}"}
        candidates = [{"passage": 2, "takeaway": step}, {"passage": 1, "takeaway": intro}]
        drafts = completion(json.dumps({"status": "keep", "candidates": candidates}))
        with patch.object(harvest, "chat_complete", side_effect=[drafts, completion('{"1":1}')]) as request:
            self.assertEqual(harvest.summarize_all(None, [article]), [intro])
        draft_payload, review_payload = [json.loads(call.args[2][1]["content"])
                                         for call in request.call_args_list]
        self.assertEqual(draft_payload["passages"], {"1": intro})
        self.assertEqual(review_payload["1"]["candidates"], candidates[1:])

    def test_training_uses_all_passages_when_there_is_no_lead(self):
        for text in ("One tip. Another tip.", "Step-by-step: Open the tool. Enter the prompt."):
            with self.subTest(text=text):
                self.assertEqual(harvest.source_passages(text, section_heading="AI TRAINING"),
                                 harvest.source_passages(text))
        text = "One tip. Step-by-step: Open the tool."
        self.assertEqual(harvest.source_passages(text, section_heading="RESEARCH"),
                         ["One tip.", "Step-by-step: Open the tool."])

    def test_publisher_sponsor_label_skips_generation_review_and_fallback(self):
        ad = {"source": "The Rundown AI", "title": "Spot your AI governance gaps",
              "description": "Take the assessment.", "editorial": True,
              "section_heading": "Presented   by Vanta"}
        story = {"source": "The Rundown AI", "title": "Gemini billing tutorial",
                 "description": "Ask for the bank row.", "section_heading": "AI TRAINING"}
        with patch.object(harvest, "MAX_REQUESTS_PER_DIGEST", 2), patch.object(
                harvest, "chat_complete", side_effect=[
                    keep("Ask for the bank row."), completion('{"2":1}'),
                ]) as request:
            self.assertEqual(harvest.summarize_all(None, [ad, story], headline_fallback=True),
                             [None, "Ask for the bank row."])
        self.assertEqual(request.call_count, 2)
        for call in request.call_args_list:
            self.assertNotIn(ad["title"], call.args[2][1]["content"])

    def test_review_promotion_clears_headline_fallback(self):
        ad = {"source": "Example", "title": "Sponsored demo", "editorial": True,
              "description": "Buy a subscription."}
        with patch.object(harvest, "chat_complete", side_effect=[
                keep("Buy a subscription."), completion('{"1":-1}')]):
            self.assertEqual(harvest.summarize_all(None, [ad], headline_fallback=True), [None])

    def test_review_budget_skips_long_evidence_without_truncating_it(self):
        article = {"source": "Example", "title": "Editorial", "editorial": True,
                   "description": "影" * 1600}
        with patch.object(harvest, "chat_complete", return_value=keep("Draft.")) as request:
            self.assertEqual(harvest.summarize_all(None, [article], headline_fallback=True),
                             ["Headline: Editorial"])
        request.assert_called_once()

    def test_review_shares_space_before_adding_alternatives(self):
        articles = [{"source": name, "title": name, "description": "A" * 950 + ".\n" + "B" * 950 + "."}
                    for name in ("First", "Second")]
        drafts = completion(json.dumps({"status": "keep", "reason": "none", "candidates": [
            {"passage": 1, "takeaway": "First draft."}, {"passage": 2, "takeaway": "Alternative."},
        ]}))
        with patch.object(harvest, "MAX_REVIEW_BYTES", 2500), patch.object(
                harvest, "chat_complete", side_effect=[drafts, drafts, completion('{"1":1,"2":1}')]) as request:
            self.assertEqual(harvest.summarize_all(None, articles), ["First draft."] * 2)
        payload = request.call_args.args[2][1]["content"]
        self.assertLessEqual(len(payload.encode()), 2500)
        for story in json.loads(payload).values():
            self.assertEqual(story["passages"], {"1": "A" * 950 + "."})
            self.assertEqual(story["candidates"], [{"passage": 1, "takeaway": "First draft."}])

    def test_failed_draft_reports_which_check_failed(self):
        article = {"source": "Example", "title": "Editorial", "description": "Source."}
        truncated = completion("{")
        truncated.choices[0].finish_reason = "length"
        for reply, reason in [(truncated, "output token limit"), (completion("{"), "malformed draft JSON"),
                              (completion('{"status":"keep","candidates":[]}'), "expected one to three")]:
            with self.subTest(reason=reason), contextlib.redirect_stdout(io.StringIO()) as log, patch.object(
                    harvest, "chat_complete", return_value=reply) as request:
                self.assertEqual(harvest.summarize_all(None, [article]), [None])
                self.assertIn(reason, log.getvalue())
                request.assert_called_once()

    def test_causal_wording_and_fallback_are_separate(self):
        source = "Sierra says outcome-based pricing helped double its run-rate revenue."
        article = {"source": "TechCrunch AI", "description": source, "editorial": True,
                   "title": " ".join(str(i) for i in range(20))}
        for draft, accepted in ((source, True), (source.replace("helped double", "alone doubled"), False),
                                (source.replace("helped double", "prevented growth in"), False)):
            for number in (1, "1"):
                row = {"status": "keep", "passage": number, "takeaway": draft}
                for fallback in (False, True):
                    with self.subTest(draft=draft, number=number, fallback=fallback), patch.object(
                            harvest, "chat_complete", side_effect=[
                                completion(json.dumps(row)), completion('{"1":1}'),
                            ]) as request:
                        expected = source if accepted else harvest.headline(article) if fallback else None
                        self.assertEqual(harvest.summarize_all(
                            None, [article], headline_fallback=fallback), [expected])
                        self.assertEqual(request.call_count, 2 if accepted else 1)

    def test_unclassified_ad_with_rejected_keep_reply_has_no_headline(self):
        article = {"source": "The Rundown AI", "title": "Spot your AI governance gaps",
                   "description": "Vanta’s AI governance assessment is a free, 10-minute benchmark."}
        reply = keep("Benchmark your AI governance maturity with Vanta’s 15-minute assessment.")
        with patch.object(harvest, "chat_complete", return_value=reply):
            self.assertEqual(harvest.summarize_all(None, [article], headline_fallback=True), [None])

    def test_explicit_ad_never_falls_back_and_unknown_outage_item_is_skipped(self):
        articles = [{"source": "Example", "title": title, "description": "Example article.",
                     "editorial": editorial} for title, editorial in
                    [("Ad", True), ("Editorial", True), ("Unknown", False)]]
        replies = [completion('{"status":"skip","reason":"promotion"}'), RuntimeError("outage")]
        with patch.object(harvest, "chat_complete", side_effect=replies) as request:
            self.assertEqual(harvest.summarize_all(None, articles, headline_fallback=True),
                             [None, "Headline: Editorial", None])
            self.assertEqual(request.call_count, 2)

    def test_publisher_order_cap_and_evidence_alignment(self):
        articles = [{"source": source, "title": str(i), "description": f"Source sentence {i}."}
                    for i, source in enumerate(["A", "A", "B", "C", "A"])]
        def respond(client, model, messages, *, response_format=None):
            story = json.loads(messages[1]["content"])
            if messages[0]["content"] == harvest.REVIEW_INSTRUCTIONS:
                return completion(json.dumps({story_id: 1 for story_id in story}))
            quote = story["passages"]["1"] if story["title"] != "2" else "Source sentence 0."
            return completion(json.dumps({"status": "keep", "takeaway": quote, "passage": 1}))
        with patch.object(harvest, "MAX_REQUESTS_PER_DIGEST", 4), patch.object(
                harvest, "chat_complete", side_effect=respond) as request:
            self.assertEqual(harvest.summarize_all(Mock(), articles),
                             ["Source sentence 0.", None, None, "Source sentence 3.", None])
        self.assertEqual([json.loads(call.args[2][1]["content"])["title"]
                          for call in request.call_args_list[:-1]], ["0", "2", "3"])
        self.assertEqual(request.call_count, 4)


class RateLimitTests(unittest.TestCase):
    def test_client_uses_groq_endpoint_and_key(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-only"}, clear=True):
            with patch.object(harvest, "Mistral") as client:
                harvest.build_client()
        client.assert_called_once_with(api_key="test-only", server_url="https://api.groq.com/openai")

    def test_mistral_429_body(self):
        err = Exception(
            'API error occurred: Status 429. Body: {"type":"rate_limited","code":"1300"}'
        )
        self.assertTrue(is_rate_limited(err))

    def test_provider_error_logs_only_status(self):
        error = RuntimeError("untrusted response body")
        error.status_code = 402
        error.body = '{"code":"2300","message":"private diagnostic"}'
        client = Mock()
        client.chat.complete.side_effect = error
        with patch("time.sleep"), contextlib.redirect_stdout(io.StringIO()) as log:
            with self.assertRaises(RuntimeError):
                harvest.chat_complete(client, harvest.HARVEST_MODEL, [])
        self.assertIn("HTTP 402", log.getvalue())
        self.assertNotIn("private diagnostic", log.getvalue())
        self.assertNotIn("untrusted response body", log.getvalue())

    def test_zero_request_allowance_stops_after_one_attempt(self):
        error = RuntimeError("rate limited")
        error.status_code = 429
        error.headers = {"x-ratelimit-limit-requests": "0"}
        client = Mock()
        client.chat.complete.side_effect = error
        with patch("time.sleep"), self.assertRaises(RuntimeError):
            harvest.chat_complete(client, harvest.HARVEST_MODEL, [])
        client.chat.complete.assert_called_once()

    def test_other_errors_not_rate_limits(self):
        self.assertFalse(is_rate_limited(Exception("timeout connecting to api")))

    def test_gap_clears_one_request_per_second(self):
        self.assertGreaterEqual(MIN_REQUEST_GAP, 2.0)

def completion(text):
    return SimpleNamespace(choices=[
        SimpleNamespace(message=SimpleNamespace(content=text)),
    ])


def keep(text):
    return completion(json.dumps({"status": "keep", "takeaway": text, "passage": 1}))


class HarvestEntryPointTests(unittest.TestCase):
    def run_harvest(self, replies, error=None, preview=False, all_skipped=False, partial=False,
                    prepared=False):
        """Run the real script using fake feeds/provider/mail and isolated state."""
        script = Path(harvest.__file__).resolve()
        articles = [
            ("Alpha inference memory research", "A supported source about inference memory. " * 20),
            ("Beta robot actuator release", "A different source about robot actuators. " * 20),
        ]
        category = "" if all_skipped else "<category>News</category>"
        rss = ("<rss version='2.0'><channel>" + "".join(
            f"<item>{category}<title>{title}</title>"
            f"<link>https://techcrunch.com/example-{i}/</link>"
            f"<description>{description}</description></item>"
            for i, (title, description) in enumerate(articles)
        ) + "</channel></rss>").encode()
        empty_rss = b"<rss version='2.0'><channel></channel></rss>"

        def feed_response(url, **kwargs):
            return SimpleNamespace(
                status_code=200, headers={"content-type": "application/rss+xml"},
                content=rss if url == harvest.FEEDS["TechCrunch AI"]["feed"] else empty_rss,
            )

        provider = Mock()
        generation_replies = Mock(side_effect=replies)

        def respond(*, model, messages, max_tokens, response_format=None):
            self.assertEqual(max_tokens, 2048)
            self.assertIn(messages[0]["content"],
                          (harvest.TAKEAWAY_INSTRUCTIONS, harvest.REVIEW_INSTRUCTIONS))
            if messages[0]["content"] == harvest.TAKEAWAY_INSTRUCTIONS:
                self.assertTrue(response_format.json_schema.strict)
                self.assertEqual(response_format.type, "json_schema")
            else:
                self.assertIsNone(response_format)
            return generation_replies()

        provider.chat.complete.side_effect = respond
        original_dir = Path.cwd()
        initial_seen = b"an older article already delivered\n"
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / harvest.SEEN_FILE
            state.write_bytes(initial_seen)
            try:
                os.chdir(directory)
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.dict(os.environ, {
                        "GROQ_API_KEY": "test-only",
                        "GMAIL_USER": "sender@example.invalid",
                        "GMAIL_APP_PASSWORD": "test-only",
                        "GMAIL_TO": ("recipient@example.invalid,rejected@example.invalid"
                                     if partial else "recipient@example.invalid"),
                        "HARVEST_PREVIEW": "1" if preview else "0",
                    }, clear=True))
                    stack.enter_context(patch("dotenv.load_dotenv"))
                    stack.enter_context(patch("requests.get", side_effect=feed_response))
                    stack.enter_context(patch("mistralai.client.Mistral", return_value=provider))
                    stack.enter_context(patch("time.sleep"))
                    smtp = stack.enter_context(patch("smtplib.SMTP_SSL"))
                    smtp.return_value.__enter__.return_value.sendmail.return_value = (
                        {"rejected@example.invalid": (550, b"refused")} if partial else {})
                    printed = io.StringIO()
                    stack.enter_context(contextlib.redirect_stdout(printed))
                    if error:
                        with self.assertRaisesRegex(RuntimeError, error):
                            runpy.run_path(str(script), run_name="__main__")
                        smtp.assert_not_called()
                        self.assertEqual(state.read_bytes(), initial_seen)
                    else:
                        if preview or all_skipped:
                            with self.assertRaises(SystemExit) as stopped:
                                runpy.run_path(str(script), run_name="__main__")
                            self.assertIsNone(stopped.exception.code)
                            smtp.assert_not_called()
                            self.assertEqual(state.read_bytes(), initial_seen)
                            return generation_replies.call_count
                        if prepared:
                            delivery = Path(directory) / "delivery.json"
                            with patch.dict(os.environ, {"HARVEST_DELIVERY_FILE": str(delivery)}):
                                runpy.run_path(str(script), run_name="__main__")
                                smtp.assert_not_called()
                                self.assertEqual(state.read_bytes(), initial_seen)
                                calls = generation_replies.call_count
                                del os.environ["GROQ_API_KEY"]
                                with patch.dict(os.environ, {"HARVEST_SEND_PREPARED": "1"}):
                                    with self.assertRaises(SystemExit) as stopped:
                                        runpy.run_path(str(script), run_name="__main__")
                                    self.assertIsNone(stopped.exception.code)
                                self.assertEqual(generation_replies.call_count, calls)
                        else:
                            runpy.run_path(str(script), run_name="__main__")
                        mail = smtp.return_value.__enter__.return_value
                        mail.sendmail.assert_called_once()
                        if any(isinstance(reply, RuntimeError) for reply in replies):
                            message = mail.sendmail.call_args.args[2]
                            if isinstance(message, bytes):
                                message = message.decode()
                            self.assertIn("Headline: Alpha inference memory research", message)
                            self.assertIn("Headline: Beta robot actuator release", message)
                        if partial:
                            self.assertIn("partial_delivery", printed.getvalue())
                            self.assertNotIn("sent 2 articles", printed.getvalue())
                        self.assertEqual(state.read_text().splitlines(), [
                            initial_seen.decode().strip(),
                            *[harvest.title_key(title) for title, _ in articles],
                        ])
            finally:
                os.chdir(original_dir)
        return generation_replies.call_count

    def test_429_stops_after_one_call(self):
        self.assertEqual(self.run_harvest([RuntimeError("429")]), 1)

    def test_generation_outage_uses_headlines_for_unreviewed_drafts(self):
        replies = [keep("A supported source about inference memory."), RuntimeError("unavailable")]
        self.assertEqual(self.run_harvest(replies), 2)

    def test_review_outage_uses_headlines(self):
        replies = [keep("A supported source about inference memory."),
                   keep("A different source about robot actuators."), RuntimeError("unavailable")]
        self.assertEqual(self.run_harvest(replies), 3)

    def test_promotions_and_unclassified_malformed_rows_send_nothing(self):
        replies = [completion('{"status":"skip","reason":"promotion"}'), completion("not JSON")]
        self.assertEqual(self.run_harvest(replies, all_skipped=True), 2)

    def test_delivery_and_preview(self):
        for options in ({}, {"partial": True}, {"preview": True}, {"prepared": True}):
            with self.subTest(options=options):
                replies = [keep("A supported source about inference memory."),
                           keep("A different source about robot actuators."), completion('{"1":1,"2":1}')]
                self.assertEqual(self.run_harvest(replies, **options), 3)


class SourceEvidenceTests(unittest.TestCase):
    def test_article_parser_excludes_navigation_and_scripts(self):
        parser = harvest.ArticleTextParser()
        parser.feed('<nav><p>Wrong</p></nav><div class="entry-content"><p>Evidence '
                    '<strong>here</strong>.</p><script>Bad</script></div><p>Outside</p>')
        self.assertEqual(" ".join("".join(parser.parts).split()), "Evidence here.")

    def test_rejects_invented_chip_and_benchmark(self):
        article = {"title": "GPU study", "description": "Blackwell trained the models."}
        self.assertTrue(harvest.has_unsupported_identifiers("It used A100 chips.", article))
        self.assertTrue(harvest.has_unsupported_identifiers("It was 19% faster.", article))
        self.assertFalse(harvest.has_unsupported_identifiers("Blackwell was used.", article))

    def test_currency_spacing_from_live_draft(self):
        source = {"title": "", "description": "Sierra raised $1.75 billion in a Series F round, doubling its valuation to $30 billion."}
        draft = "Sierra raised $1.75\u202fbillion Series\u202fF, doubling valuation to $30\u202fbillion."
        self.assertFalse(harvest.has_unsupported_identifiers(draft, source))
        source["description"] = source["description"].replace(" billion", "\u00a0billion")
        self.assertFalse(harvest.has_unsupported_identifiers(draft, source))
        for wrong in ("$1.75B", "€1.75\u202fbillion", "$1.75\u202fmillion"):
            with self.subTest(wrong=wrong):
                self.assertTrue(harvest.has_unsupported_identifiers(wrong, source))

    def test_currency_and_magnitude_must_match_as_a_unit(self):
        source = {"title": "Sierra", "description": "Run-rate revenue reached $400 million."}
        for amount in ("$400M", "$400 billion", "$400", "€400 million"):
            with self.subTest(amount=amount):
                self.assertTrue(harvest.has_unsupported_identifiers(amount, source))
        self.assertFalse(harvest.has_unsupported_identifiers("$400 million", source))

    def test_thin_newsletter_section_keeps_only_its_own_list_items(self):
        body = ("<h6>AI TRAINING</h6><h4>Audit bills</h4><ol><li>Ask for the row.</li>"
                "<li>Check the entry.</li></ol><h6>PRESENTED BY VANTA</h6><h4>Assessment</h4>"
                "<p>Why it matters: Sign up.</p>")
        stories = harvest.split_issue({"link": "https://therundown.ai/p/bills", "summary": body},
                                      "The Rundown AI", ["therundown.ai"])
        with patch.object(harvest.requests, "get") as request:
            self.assertEqual(harvest.enrich_sources(stories), stories)
            request.assert_not_called()
        self.assertEqual([s["description"] for s in stories], ["Ask for the row.\nCheck the entry."])
        self.assertEqual(harvest.source_passages(stories[0]["description"]),
                         ["Ask for the row.", "Check the entry."])

    def test_preserves_supported_number(self):
        self.assertFalse(harvest.has_unsupported_identifiers("It was 19% faster.",
            {"title": "Study", "description": "The model was 19% faster."}))

    def test_unavailable_thin_article_keeps_feed_text(self):
        article = {"source": "TechCrunch AI", "title": "Study",
                   "url": "https://techcrunch.com/study", "description": "Thin source"}
        with patch.object(harvest.requests, "get", side_effect=harvest.requests.ConnectionError):
            self.assertEqual(harvest.enrich_sources([article]), [article])

    def test_long_feed_avoids_article_request(self):
        article = {"source": "TechCrunch AI", "title": "Study",
                   "url": "https://techcrunch.com/study", "description": "Evidence " * 100}
        with patch.object(harvest.requests, "get") as request:
            self.assertEqual(harvest.enrich_sources([article]), [article])
            request.assert_not_called()


class SmtpOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {
            "GMAIL_USER": "sender@example.invalid", "GMAIL_APP_PASSWORD": "test-only",
            "GMAIL_TO": "one@example.invalid,two@example.invalid",
        }).start()
        self.smtp = patch.object(harvest.smtplib, "SMTP_SSL").start()
        self.mail = self.smtp.return_value.__enter__.return_value

    def test_full_acceptance_is_counted(self):
        self.mail.sendmail.return_value = {}
        self.assertEqual(harvest.send_email("<p>Lesson</p>"), (2, 0))
        self.mail.sendmail.assert_called_once()

    def test_partial_refusals_are_counted(self):
        self.mail.sendmail.return_value = {"two@example.invalid": (550, b"refused")}
        self.assertEqual(harvest.send_email("<p>Lesson</p>"), (1, 1))

    def test_timeout_is_uncertain_and_does_not_expose_details(self):
        self.mail.sendmail.side_effect = TimeoutError("one@example.invalid test-only")
        with self.assertRaisesRegex(RuntimeError, "smtp_uncertain") as stopped:
            harvest.send_email("<p>Lesson</p>")
        self.assertNotIn("example.invalid", str(stopped.exception))
        self.assertNotIn("test-only", str(stopped.exception))
        self.mail.sendmail.assert_called_once()

    def test_all_refusals_are_sanitized(self):
        self.mail.sendmail.side_effect = harvest.smtplib.SMTPRecipientsRefused({
            "one@example.invalid": (550, b"private server details")})
        with self.assertRaisesRegex(RuntimeError, "smtp_rejected") as stopped:
            harvest.send_email("<p>Lesson</p>")
        self.assertNotIn("example.invalid", str(stopped.exception))

    def test_login_failure_is_not_sent(self):
        self.mail.login.side_effect = harvest.smtplib.SMTPAuthenticationError(535, b"private")
        with self.assertRaisesRegex(RuntimeError, "smtp_not_sent"):
            harvest.send_email("<p>Lesson</p>")
        self.mail.sendmail.assert_not_called()

    def test_cleanup_failure_preserves_confirmed_acceptance(self):
        self.mail.sendmail.return_value = {}
        self.smtp.return_value.__exit__.side_effect = harvest.smtplib.SMTPServerDisconnected("private")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(harvest.send_email("<p>Lesson</p>"), (2, 0))

    def test_data_rejection_is_definite(self):
        self.mail.sendmail.side_effect = harvest.smtplib.SMTPDataError(550, b"private")
        with self.assertRaisesRegex(RuntimeError, "smtp_rejected"):
            harvest.send_email("<p>Lesson</p>")


if __name__ == "__main__":
    unittest.main()
