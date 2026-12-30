#!/usr/bin/env python3
"""Regression checks for feed fetching and link validation."""

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import ssl
import unittest
from unittest.mock import Mock, patch

import fetch_and_summarize as harvest

from fetch_and_summarize import (
    MIN_REQUEST_GAP,
    looks_like_feed,
    safe_link,
    unwrap_article_url,
)


def accept_first(stories):
    return {key: {"decision": "first", "evidence": story["passage"]} for key, story in stories.items()}


class SafeLinkTests(unittest.TestCase):
    def test_ambiguous_or_malformed_links_fail_closed(self):
        for url in (r"https://example.invalid\@techcrunch.com/news", "https://[invalid",
                    "https://name@techcrunch.com/", "https://techcrunch.com:8080/",
                    "https://techcrunch.com\n.example.org/", "https://%41.techcrunch.com/"):
            with self.subTest(url=url):
                self.assertFalse(safe_link(url, "techcrunch.com"))
                self.assertFalse(safe_link(unwrap_article_url(url), "techcrunch.com"))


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


def stream_feed(body, status=200):
    response = Mock(status_code=status, headers={"content-type": "application/rss+xml"})
    response.iter_content.return_value = iter([body])
    return contextlib.nullcontext(response)


class FeedSelectionTests(unittest.TestCase):
    def test_venturebeat_feed_order_and_fallback(self):
        source = "VentureBeat AI"
        urls = harvest.FEEDS[source]["feed"]
        direct, bing = urls
        good = (b"<rss version='2.0'><channel><item><title>AI research</title>"
                b"<link>https://venturebeat.com/technology/report</link></item></channel></rss>")
        stale = good.replace(b"<item>", b"<item><pubDate>Sat, 01 Jan 2000 12:00:00 GMT</pubDate>")
        for actions, expected, first in (
            ("true", [bing], (good, 200)),
            ("false", [direct], (good, 200)),
            ("true", [bing, direct], (stale, 200)),
            ("true", [bing, direct], (good.replace(b"venturebeat.com", b"example.org"), 200)),
            ("true", [bing, direct], (b"<rss/>", 200)),
            ("false", [direct, bing], (b"", 429)),
        ):
            with self.subTest(actions=actions, first=first), patch.dict(
                    os.environ, {"GITHUB_ACTIONS": actions}), patch.object(
                    harvest.requests, "get", side_effect=[stream_feed(*first), stream_feed(good)]) as get:
                self.assertEqual(harvest.download_feed(urls, source), good)
                self.assertEqual([call.args[0] for call in get.call_args_list], expected)
                self.assertTrue(all(not call.kwargs["allow_redirects"] for call in get.call_args_list))
                self.assertEqual(urls, [direct, bing])

    def test_redirect_is_closed_before_requests_can_buffer_it(self):
        response = Mock(is_redirect=True)
        with self.assertRaises(harvest.requests.RequestException):
            harvest.reject_redirect(response, stream=True)
        response.close.assert_called_once()
        response.iter_content.assert_not_called()

    def test_redirect_and_oversized_feed_use_backup(self):
        for failed in (stream_feed(b"", 302), stream_feed(b"x" * 33)):
            with patch.object(harvest, "FEED_MAX_BYTES", 32), patch.object(
                    harvest.requests, "get", side_effect=[failed, stream_feed(b"<rss/>")]) as get:
                self.assertEqual(harvest.download_feed(["first", "second"], "test"), b"<rss/>")
                for call in get.call_args_list:
                    self.assertTrue(call.kwargs["stream"])
                    self.assertFalse(call.kwargs["allow_redirects"])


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

    def test_venturebeat_filters_site_wide_results_before_shortlisting(self):
        entries = [
            ("media/advertise", "Reach enterprise AI buyers", "AI community"),
            ("business/finance", "Genomics financing", "Sample preparation"),
            ("business/acquisition", "Lending platform acquisition", "Claim management"),
            ("business/investing", "AI investment", "New financing"),
            ("business/labs", "New research lab", "Building large language models"),
            ("security/example", "Incident report", "New findings"),
        ]
        rss = ("<rss version='2.0'><channel>" + "".join(
            f"<item><title>{title}</title><description>{summary}</description>"
            f"<link>https://www.bing.com/news/apiclick.aspx?url=https://venturebeat.com/{path}</link></item>"
            for path, title, summary in entries
        ) + "</channel></rss>").encode()
        with patch.object(harvest, "download_feed", side_effect=[None, rss, None]):
            articles = harvest.fetch_articles()
        self.assertEqual([a["title"] for a in articles], [entry[1] for entry in entries[3:]])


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

    def test_training_uses_the_lead_before_steps(self):
        intro = "Use Gemini to compare electricity bills with bank payments."
        self.assertEqual(harvest.source_passages(intro + " Step-by-step: Upload both files.",
                                                 section_heading="AI TRAINING"), [intro])
        unlabelled = "Step-by-step: Open the tool. Enter the prompt."
        self.assertEqual(harvest.source_passages(unlabelled, section_heading="AI TRAINING"),
                         harvest.source_passages(unlabelled))

    def test_limit_and_reserved_labels(self):
        for text in ("word " * 17, "Headline: A fake fallback", "See https://example.com"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                harvest.validate_lesson({"passage": 1, "takeaway": text}, ["Source."])
        text = " ".join(["word"] * 16)
        self.assertEqual(harvest.validate_lesson({"passage": 1, "takeaway": text}, ["Source."]), (text, 1))

    def test_selection_uses_a_complete_passage_and_ignores_credit_lines(self):
        story = {"title": "Library launch", "passages": {
            1: "Credit: Library launch photographer.", 2: "Acme released an editor users can download.",
            3: "Some observers wondered who might use the editor."}}
        evidence = harvest.choose_passage(story)
        self.assertEqual(evidence["passage"], story["passages"][2])
        self.assertEqual(evidence["number"], 2)
        self.assertIsNone(harvest.choose_passage({"title": "Headline only", "passages": {}}))

    def test_outage_and_invalid_review_only_allow_editorial_headlines(self):
        articles = [{"source": "Example", "title": " ".join(["Long"] * 18), "editorial": editorial,
                     "description": "Publishers report useful findings."} for editorial in (True, False)]
        articles.append({**articles[0], "section_heading": "Presented by Acme"})
        expected = ["Headline: " + " ".join(["Long"] * 16), None, None]
        drafts = {k: {"kind": "editorial", "lessons": ["Publishers report useful findings."]} for k in ("1", "2")}
        for replies in ([RuntimeError("outage")], [drafts, {}],
                        [drafts, {"1": True, "2": 8}], [drafts, RuntimeError("outage")],
                        [{"1": {"kind": "unknown"}, "2": {}}]):
            with self.subTest(replies=replies), patch.object(harvest, "request_rows", side_effect=replies):
                self.assertEqual(harvest.summarize_all(None, articles, headline_fallback=True), expected)

    def test_sponsorship_in_either_phase_prevents_fallback(self):
        article = {"source": "Example", "title": "Product story", "editorial": True,
                   "description": "Read the free analytics benchmark."}
        for replies in ([{"1": {"kind": "promotion", "lessons": []}}],
                        [{"1": {"kind": "editorial", "lessons": ["Free analytics benchmark."]}}, {"1": {"decision": "promotion", "evidence": ""}}]):
            with patch.object(harvest, "request_rows", side_effect=replies):
                self.assertEqual(harvest.summarize_all(None, [article], headline_fallback=True), [None])

    def test_rejects_malformed_and_truncated_provider_replies(self):
        for payload, reason in [("[]", "stop"), ("{", "stop"), ("{}", "length")]:
            reply = completion(payload)
            reply["choices"][0]["finish_reason"] = reason
            with patch.object(harvest, "chat_complete", return_value=reply), self.assertRaises(ValueError):
                harvest.request_rows(None, "test", {"1": {}}, "check_lessons", {"type": "integer"})


class DigestCoverageTests(unittest.TestCase):
    def test_shortlist_reserves_space_for_sparse_publishers(self):
        items = [{"source": source, "description": "News"} for source in ["A"] * 20 + ["B", "C"]]
        self.assertEqual(harvest.select_fresh(items), items[:16] + items[-2:])

    def test_event_before_procedural_detail(self):
        lead = "Nvidia missed the deadline to file its quarterly report with the SEC."
        detail = "Instead, CFO Colette Kress filed a notification of late filing requesting extra time."
        chosen = harvest.choose_passage({"title": "Nvidia CFO filing requests extra time",
                                         "passages": {1: lead, 2: detail}})
        self.assertEqual(chosen["passage"], lead)

    def test_skip_empty_commentary(self):
        story = {"title": "The contract", "passages": {1: "The important word is contract."}}
        self.assertIsNone(harvest.choose_passage(story))
        story["passages"][2] = "Qwen4 costs $0.55 per Intelligence Index task."
        self.assertEqual(harvest.choose_passage(story)["number"], 2)


    @staticmethod
    def articles(counts):
        names = ("TechCrunch AI", "VentureBeat AI", "The Rundown AI")
        return [{"source": name, "title": f"{name} result {i}", "editorial": True,
                 "description": f"{name} published result {i}."}
                for name, count in zip(names, counts) for i in range(count)]

    def run_batches(self, articles, fail_at=None):
        calls = []

        def respond(client, prompt, stories, phase, schema):
            calls.append((phase, list(map(int, stories))))
            if len(calls) == fail_at:
                raise RuntimeError("Provider rate-limited")
            if phase == "write_lessons":
                return {k: {"kind": "editorial", "lessons": [e["passage"]]} for k, e in stories.items()}
            return accept_first(stories)

        log = io.StringIO()
        with patch.object(harvest, "request_rows", side_effect=respond), contextlib.redirect_stdout(log):
            summaries = harvest.summarize_all(None, articles, headline_fallback=True)
        return summaries, calls, log.getvalue()

    def test_december_4_all_17_reach_writer_and_reviewer_once(self):
        articles = self.articles((4, 3, 10))
        summaries, calls, log = self.run_batches(articles)
        batches = [[1, 5, 8, 2, 6, 9], [3, 7, 10, 4, 11, 12], [13, 14, 15, 16, 17]]
        self.assertEqual(calls, [(phase, ids) for ids in batches for phase in ("write_lessons", "check_lessons")])
        self.assertEqual(summaries, [a["description"] for a in articles])
        self.assertIn("6 Groq request(s), 0 excluded, 0 deferred", log)

    def test_over_capacity_defers_without_headlines(self):
        articles = self.articles((4, 3, 14))
        summaries, calls, log = self.run_batches(articles)
        self.assertEqual(len(calls), 6)
        self.assertEqual(summaries[:18], [a["description"] for a in articles[:18]])
        self.assertEqual(summaries[18:], [None] * 3)
        self.assertIn("request budget: [19, 20, 21]", log)
        self.assertIn("0 excluded, 3 deferred", log)

    def test_later_review_outage_preserves_first_batch_and_defers_last_batch(self):
        articles = self.articles((4, 3, 10))
        articles[2]["editorial"] = False
        summaries, calls, log = self.run_batches(articles, fail_at=4)
        self.assertEqual(len(calls), 4)
        for story_id in calls[0][1]:
            self.assertEqual(summaries[story_id - 1], articles[story_id - 1]["description"])
        for story_id in calls[2][1]:
            article = articles[story_id - 1]
            self.assertEqual(summaries[story_id - 1], harvest.headline(article) if article["editorial"] else None)
        self.assertEqual(summaries[12:], [None] * 5)
        self.assertIn("provider failure: [13, 14, 15, 16, 17]", log)
        self.assertIn("1 excluded, 5 deferred", log)

    def test_reserves_both_calls_before_starting_a_batch(self):
        articles = self.articles((4, 3, 10))
        with patch.object(harvest, "MAX_REQUESTS_PER_DIGEST", 3):
            summaries, calls, log = self.run_batches(articles)
        self.assertEqual(len(calls), 2)
        self.assertEqual(summaries.count(None), 11)
        self.assertIn("0 excluded, 11 deferred", log)

    def test_display_groups_are_stable_and_escaped(self):
        names = ["VentureBeat AI", "TechCrunch AI", "The Rundown AI", "The Rundown AI"]
        items = [dict(source=n, summary=f"Item {i} <script>", url="https://example.org/") for i, n in enumerate(names)]
        body = harvest.build_html(items)
        self.assertEqual(body.count("<br>"), 2)
        self.assertEqual([body.index(f"Item {i}") for i in (2, 3, 1, 0)],
                         sorted(body.index(f"Item {i}") for i in range(4)))
        self.assertNotIn("<script>", body)
        self.assertEqual([a["source"] for a in items], names)

    def test_only_the_leading_publisher_label_is_a_link(self):
        article = {"source": "The Rundown AI", "summary": 'Compare A & B <safely>.',
                   "url": "https://therundown.ai/p/story?a=1&b=2"}
        self.assertEqual(harvest.build_html([article]),
                         '<html><body><p><a href="https://therundown.ai/p/story?a=1&amp;b=2">'
                         'THE RUNDOWN AI:</a> Compare A &amp; B &lt;safely&gt;.</p></body></html>')


# Short excerpts from the two fixed releases. The bad drafts reproduce observed errors.
# Indices are local to a digest. The writer never receives an expected answer.
DECEMBER = [
    ("Cursor", "OpenAI reverses Cursor cutoff after new deal with SpaceX",
     "keeps OpenAI models available in Grok Build (formerly Cursor) and will expand access to Astra models",
     ["OpenAI models", "Cursor"], "news",
     "Developers retain access to OpenAI models in Cursor, now called Grok Build.",
     "OpenAI reversed the Cursor cutoff after new agreement with SpaceX"),
    ("Sanders", "Bernie Sanders calls on Congress",
     "legislation is passed that pauses advanced AI and bans superintelligence,” Sanders said.",
     ["Sanders", "superintelligence"], "news",
     "Bernie Sanders called for legislation to pause advanced AI and ban superintelligence.",
     "Push for legislation pausing advanced AI and banning superintelligence."),
    ("Gemini Live", "Google unveils Gemini 4 Live",
     "initial audio latency to 0.39 seconds—more than three times faster than its predecessor—while pricing active audio at roughly $0.023 per minute combined.",
     ["initial audio latency", "0.39"], "news",
     "Gemini 4 Live delivers 0.39 seconds initial audio latency, costing about $0.023 per active audio minute.",
     "Use Gemini 4 Live for faster audio, latency 0.39 s, cost $0.023/min."),
    ("NSA", "NSA cites AI discoveries in encryption warning",
     "told owners, operators and vendors of national security systems to speed up their move to post-quantum cryptography immediately.",
     ["post-quantum"], "news",
     "NSA urged national security systems owners, operators and vendors to accelerate post-quantum migration.",
     "Accelerate post-quantum migration; NSA cited AI discoveries urging faster shift."),
    ("Ergo", "Amazon goes open-weight with fast, cheap Ergo",
     "Amazon just released Ergo, an open-weight AI (free to download and run)",
     ["Ergo", "open-weight"], "news",
     "Companies can download Amazon’s open-weight Ergo model and run it themselves.",
     "Headline: Amazon goes open-weight with fast, cheap Ergo"),
]
ORIGINAL = [
    ("Sierra", "Sierra doubles valuation",
     "The company late last month said its outcome-based pricing model has helped it double its run-rate revenue to $400 million within five months.",
     ["outcome-based pricing", "run-rate revenue"], "news",
     "Sierra said outcome-based pricing helped double run-rate revenue to $400 million within five months.",
     "Sierra’s outcome-based pricing doubled run-rate revenue to $400 million within five months."),
    ("Gemini billing", "Test Gemini 4 Neon on finding billing errors",
     "you’ll put Google’s new Gemini 4 Neon to work on an everyday job: reading a year of electricity bills against your bank’s payment history",
     ["Gemini 4 Neon", "electricity bills"], "tutorial",
     "Ask Gemini 4 Neon to compare electricity bills with bank payments to find billing errors.",
     "Gemini 4 Neon asks users to compare electricity bills with bank payments."),
    ("VentureBeat", "Your ML model passed every test. Here’s what those tests might have missed",
     "Before any ship decision, ask for the leakage audit: How was the eval set constructed",
     ["leakage"], "tutorial",
     "Before deploying an ML model, audit training and evaluation data for leakage.",
     "Check those spots yourself before trusting the output."),
    ("Vanta", "Spot your AI governance gaps", "Take the assessment .", [], "promotion", None, None),
]


# Recorded failures from the December 4 live run. Answers are test oracles only.
DEC4_EDITORIAL = [
    ("Ad tools for outside businesses",
     "Although the initial offering is limited to customers who have built their websites and web apps on "
     "Emergent, the startup plans to make its advertising tools available to businesses outside its platform.",
     "Emergent customers keep using advertising tools on Emergent; other businesses will get access later.",
     "Emergent plans to offer its advertising tools to businesses outside its platform."),
    ("The most important indicator in AI hasn’t turned red yet",
     "Investors looking for early warning are paying particular attention to GPU rental prices, "
     "watching for early signs of a market correction.",
     "Nvidia scandals have rattled AI economics, raising fears of a GPU bubble burst.",
     "Investors track GPU rental prices for early signs of a market correction."),
    ("The AI encryption ‘bombshell’ lands as theory (for now)",
     "Anthropic published four papers on findings from an internal Claude model, including a weak spot in "
     "the new encryption built to survive future quantum computers, though the company says it poses no "
     "threat to anything in use today.",
     "Anthropic’s papers reveal a weak spot in new quantum-resistant encryption.",
     "Anthropic says the encryption weakness poses no threat to systems in use today."),
]


class EvidenceReviewTests(unittest.TestCase):
    def test_portable_preferences_need_the_reuse_step(self):
        prompt = ("Open the AI you use most and paste this in: write an About Me document. "
                  "Include how I like you to talk to me.")
        self.assertIsNone(harvest.source_step({"passage": prompt}))
        passage = prompt + "\nAnswer questions\nSave the final version\nPaste it at the start of any new chat"
        story = {"title": "About Me", "passage": harvest.source_passages(passage)[0],
                 "candidates": ["Ask your AI to generate an About Me document."], "source_id": "S1:P1"}
        lesson = harvest.review_lesson({"decision": "first", "evidence": "S1:P1"}, story)
        self.assertIn("new chats", lesson)
        self.assertIn("preferences", lesson)
        self.assertLessEqual(len(lesson.split()), 16)

    def test_clipped_voice_quote_uses_complete_app_rollout(self):
        story = {"title": "Google voice", "passage": "Google released Gemini 4 Live and Gemini 4 Live Translate, "
                 "new voice models, with both rolling out across Google’s apps and coming to glasses on Dec. 10."}
        row = {"decision": "source_sentence", "evidence": "Google released new voice models."}
        self.assertEqual(harvest.review_lesson(row, story),
                         "Gemini 4 Live and Gemini 4 Live Translate are rolling out across Google’s apps.")


    def test_future_license_is_not_current_access(self):
        story = {"title": "MiniMax M4", "passage": "MiniMax unveiled M4 with a promise to make it available under an open weights license."}
        with self.assertRaisesRegex(ValueError, "promised open weights"):
            harvest.checked_draft("MiniMax unveiled M4 with an open‑weights license.", story)
        valid = "MiniMax unveiled M4 and promised open weights."
        self.assertEqual(harvest.checked_draft(valid, story), valid)

    def test_source_reference_is_bound_to_story_and_passage(self):
        sentence = "Nvidia missed the filing deadline for its quarterly report."
        story = {"source_id": "S2:P1", "title": "Nvidia", "passage": sentence, "candidates": [sentence]}
        row = {"decision": "first", "evidence": "S2:P1"}
        self.assertEqual(harvest.review_lesson(row, story), sentence)
        for change in ({"evidence": "S1:P1"}, {"evidence": "S2:P2"}, {"decision": "source_sentence"}):
            with self.assertRaises(ValueError):
                harvest.review_lesson({**row, **change}, story)


    def test_december_5_reviewed_drafts_render_one_lesson_per_publisher(self):
        # The branch preview approved the revenue and charting inaccuracies below.
        cases = [
            ("TechCrunch AI", "OpenAI revenue", "OpenAI had reached about $50 billion in annualized revenue "
             "by the end of November, sources tell the Wall Street Journal.",
             "OpenAI’s annual revenue reached roughly $50 billion by November’s end.",
             "Wall Street Journal sources reported OpenAI reached about $50 billion in annualized revenue by November’s end."),
            ("VentureBeat AI", "Debugging benchmark", "Google’s Gemini 4 Neon led the field with 10 passes "
             "out of 15 trials in real-world debugging.",
             "Google’s Gemini 4 Neon passed 10 of 15 real-world debugging trials, leading the test.",
             "Google’s Gemini 4 Neon passed 10 of 15 real-world debugging trials, leading the test."),
            ("The Rundown AI", "Turn survey comments into a chart", "In this guide, you’ll turn written "
             "survey answers into a chart. AI suggests themes and tags every answer, your spreadsheet "
             "counts the tags and draws the chart, and AI writes the summary.",
             "Use the AI tool to turn survey answers into a bar chart and summary.",
             "AI tags survey answers, and your spreadsheet counts the tags and draws the chart."),
        ]
        articles = [{"source": name, "title": title, "description": text + "\nStep-by-step: Enter data."
                     if name == "The Rundown AI" else text, "section_heading": "AI TRAINING"
                     if name == "The Rundown AI" else "", "editorial": True, "url": f"https://example.org/{i}"}
                    for i, (name, title, text, *_) in enumerate(cases, 1)]
        def reply(key, prompt, stories, phase, schema):
            if phase == "write_lessons":
                return {k: {"kind": "editorial", "lessons": [cases[int(k)-1][3]]} for k in stories}
            return accept_first(stories)
        with patch.object(harvest, "request_rows", side_effect=reply) as calls:
            results = harvest.summarize_all(None, articles, headline_fallback=True)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(results, [case[-1] for case in cases])
        for story, result in zip(articles, results):
            self.assertLessEqual(len(result.split()), 16)
            self.assertIn(f'<a href="{story["url"]}">{story["source"].upper()}:</a>',
                          harvest.build_html([dict(story, summary=result)]))

    def test_selects_reported_investment_over_headline_overlap(self):
        story = {"title": "Chip demand and Arizona factories", "passages": {
            1: "Everyone wants more chips for Arizona factories.",
            2: "The company said Friday it will invest another $100 billion in its Arizona campus."}}
        self.assertEqual(harvest.choose_passage(story)["number"], 2)

    def test_review_repairs_rejected_drafts_from_the_actual_source(self):
        repair = "Compare supplier quotes in your spreadsheet."
        article = {"title": "Budget spreadsheet tutorial", "section_heading": "AI TRAINING", "source": "News",
                   "description": ("In this guide, you will check prices for each line in a proposed budget. "
                                   + repair + "\nStep-by-step: Enter the quotes.")}
        def review(key, prompt, stories, phase, schema):
            if phase == "write_lessons":
                return {"1": {"kind": "editorial", "lessons": ["word " * 22]}}
            self.assertEqual(stories["1"]["candidates"], [])
            return {"1": {"decision": "source_sentence", "evidence": repair}}
        with patch.object(harvest, "request_rows", side_effect=review) as calls:
            self.assertEqual(harvest.summarize_all(None, [article]), [repair])
        self.assertEqual(calls.call_count, 2)

    def test_repair_cannot_clip_a_condition_or_invent_a_sentence(self):
        text = "Atlas passed the debugging trials only when the network was available."
        story = {"title": "Atlas benchmark", "passage": text, "candidates": []}
        for quote in ("Atlas passed the debugging trials", "Atlas always passes.", "the debugging trials"):
            with self.subTest(quote=quote), self.assertRaises(ValueError):
                harvest.review_lesson({"decision": "source_sentence", "evidence": quote}, story)

    def test_review_cannot_cite_other_figures_or_an_absent_candidate(self):
        story = {"title": "Results", "passage": "Atlas passed 10 trials. Vega passed 2 trials.",
                 "candidates": ["Atlas passed 10 trials."]}
        for decision, proof in (("first", "Vega passed 2 trials."), ("second", story["passage"]),
                                ("first", "This evidence was invented.")):
            with self.subTest(decision=decision, proof=proof), self.assertRaises(ValueError):
                harvest.review_lesson({"decision": decision, "evidence": proof}, story)

    def test_partial_rollout_and_future_device_availability_are_distinct(self):
        story = {"title": "Google releases voice models", "passage":
                 "Both models are rolling out across Google’s apps and coming to its smart glasses on Dec. 10."}
        with self.assertRaisesRegex(ValueError, "rollout"):
            harvest.checked_draft("Both models are now in apps and smart glasses Dec. 10.", story)
        harvest.checked_draft("Google’s voice models are rolling out across its apps.", story)

    def test_review_preserves_sourced_annualized_revenue_and_estimate(self):
        passage = ("Atlas had reached about $60 million in annualized revenue by the end of May, "
                   "sources told the City Journal.")
        wrong = "Atlas earned about $60 million by May’s end."
        story = {"title": "Atlas finances", "passage": passage, "candidates": [wrong]}
        row = {"decision": "first", "evidence": "about $60 million in annualized revenue"}
        self.assertEqual(harvest.review_lesson(row, story),
                         "City Journal sources reported Atlas reached about $60 million "
                         "in annualized revenue by May’s end.")
        with self.assertRaisesRegex(ValueError, "approximation"):
            harvest.checked_draft("Atlas reached $60 million in annualized revenue.", story)

    def test_tutorial_keeps_the_spreadsheet_and_ai_tasks_separate(self):
        passage = ("In this guide, you’ll turn written survey answers into a chart. "
                   "AI suggests themes and tags every answer, your spreadsheet counts the tags "
                   "and draws the chart, and AI writes the summary.")
        story = {"title": "Chart survey comments", "passage": passage,
                 "candidates": ["Use AI to chart and summarize survey answers."]}
        row = {"decision": "first", "evidence": "turn written survey answers into a chart"}
        self.assertEqual(harvest.review_lesson(row, story),
                         "AI tags survey answers, and your spreadsheet counts the tags and draws the chart.")

    def test_reviewer_cannot_merge_rollout_dates_even_with_a_passing_draft(self):
        passage = ("Atlas released Voice Pro and Voice Translate, new models, with both rolling out "
                   "across Atlas apps and coming to its glasses on Dec. 10.")
        story = {"title": "Atlas voice release", "passage": passage, "candidates":
                 ["Voice Pro and Voice Translate roll out on apps and glasses on Dec. 10."]}
        row = {"decision": "first", "evidence": "rolling out across Atlas apps and coming to its glasses on Dec. 10."}
        self.assertEqual(harvest.review_lesson(row, story), "Voice Pro and Voice Translate are rolling out across Atlas apps.")

    def test_backup_blurb_cannot_supply_a_benchmark_score_seen_only_in_full_article(self):
        story = {"title": "Gemini leads our debugging benchmark", "passage":
                 "Gemini 4 Neon shows genuine tenacity on multi-bug debugging—if you can tame its cache miss rate."}
        with self.assertRaisesRegex(ValueError, "unsupported identifier"):
            harvest.checked_draft("Gemini 4 Neon passed 10 of 15 debugging trials.", story)
        harvest.checked_draft("Gemini 4 Neon handles multi-bug debugging if teams manage its cache miss rate.", story)

    def test_evaluator_scope_remains_attributed_to_the_named_assessment(self):
        passage = ("Alex Meinke, the head of research at Apollo Research, said on social media that "
                   "“OpenAI has interpreted the full scope of our assessment to be one part of one model’s training.”")
        story = {"title": "Independent assessment", "passage": passage, "candidates":
                 ["OpenAI limited outside evaluators to one model’s training."]}
        row = {"decision": "first", "evidence": "full scope of our assessment to be one part of one model’s training"}
        self.assertEqual(harvest.review_lesson(row, story),
                         "Alex Meinke says OpenAI defined Apollo Research’s assessment as one part of one model’s training.")

    def test_benchmark_result_beats_a_reference_to_another_model_launch(self):
        story = {"title": "Nine models tested", "passages": {
            1: "Yet in our evaluation, including a newly launched open-weight model, surprising results emerged.",
            2: "Atlas led the field with 10 passes out of 15 debugging trials."}}
        self.assertEqual(harvest.choose_passage(story)["number"], 2)

    def test_malformed_rejection_cannot_unlock_a_quote(self):
        story = {"title": "Acme Studio speeds up speech", "candidates": [],
                 "passage": "Acme Studio cuts median audio latency to 1.4 seconds—two times faster than its predecessor."}
        with self.assertRaisesRegex(ValueError, "invalid review rejection"):
            harvest.review_lesson({"decision": "unsupported_claim"}, story)

    def test_model_identifier_uses_equivalent_hyphens(self):
        article = {"title": "", "description": "Alibaba released Qwen4-35B-A3B."}
        self.assertFalse(harvest.has_unsupported_identifiers("Alibaba released Qwen4‑35B‑A3B.", article))
        self.assertTrue(harvest.has_unsupported_identifiers("Alibaba released Qwen4‑36B‑A3B.", article))


class DecemberEditorialTests(unittest.TestCase):
    def test_december_29_preview_rejects_context_and_evidence_errors(self):
        examples = [
            ("AI agents targeted Exchange servers using flaws patched in 2021.",
             "AI agents exploited Exchange flaws patched in 2021.",
             "AI agents targeted Exchange servers using flaws patched in 2021."),
            ("AI labs studied famous conjectures including Millennium Prize problems.",
             "AI solved several Millennium Prize problems.",
             "AI labs studied Millennium Prize problems."),
            ("Founders worry OpenAI could wipe out their products tomorrow.",
             "AI giants moving up the stack worry founders OpenAI or Anthropic could wipe out tomorrow.",
             "Founders worry OpenAI could wipe out their products."),
            ("AI tools may increase demand for cybersecurity workers in 2027.",
             "2027 could bring more opportunities in cybersecurity.",
             "AI tools may increase demand for cybersecurity workers in 2027."),
        ]
        for passage, bad, good in examples:
            evidence = {"title": "AI news", "passage": passage}
            with self.subTest(draft=bad):
                with self.assertRaises(ValueError):
                    harvest.checked_draft(bad, evidence)
                self.assertEqual(harvest.checked_draft(good, evidence), good)

    def test_december_29_preview_prefers_substantive_evidence(self):
        examples = [
            ("AI's gift to workers in 2027", "As for 2027, it could bring more opportunities in cybersecurity.",
             "Research from MIT and Microsoft found that tech companies using AI tools hired fewer junior programmers."),
            ("Oh My Pi maintainers missed a security fix", "Maintainers missed it, and a researcher used the flaw.",
             "Oh My Pi's AI reviewer said a security fix needed a maintainer's decision."),
            ("Can AI be controlled?", "At its best, perplexity offers a way to measure AI capabilities.",
             "That measure, known as perplexity, tracks how well an AI model predicts the next word."),
            ("Startup investments", "Which companies made the most startup investments?",
             "According to PitchBook data, Nvidia participated in 139 investment deals in 2026."),
            ("Robot sales", "Robots will be bigger than cars.",
             "Acme CEO Lee expects robot profits to surpass car profits within four years."),
            ("Cheaper AI in 2027", "The question in 2027 will be whether AI gets cheaper.",
             "Since summer, token usage surged 89%, but spending remained flat."),
            ("Competition for startups", "The question for startups is whether they can compete.",
             "Founders fear large AI labs could replace their products."),
        ]
        for title, weak, good in examples:
            with self.subTest(title=title):
                chosen = harvest.choose_passage({"title": title, "passages": {1: weak, 8: good}})
                self.assertEqual(chosen["passage"], good)

    def test_review_cannot_restore_an_unresolved_publisher_sentence(self):
        sentence = "Maintainers missed it, and a researcher used the flaw to change the main branch."
        row = {"decision": "source_sentence", "evidence": sentence}
        with self.assertRaisesRegex(ValueError, "surrounding context"):
            harvest.review_lesson(row, {"title": "Code review", "passage": sentence})

    def test_dependent_openings_fail_for_drafts_and_publisher_replacements(self):
        for sentence in (
            "I call this trend pace-quitting.",
            "Beyond that, the software will cost $199 per month.",
            "The company said it made a deal with Instinct.",
            "The nonprofit urged the watchdog to block Muse.",
            "Meta distributes the model through its developer portal and Hugging Face.",
            "The article asks how AI agents might pursue conflicting goals.",
            "The cyberattacks came amid mounting concerns across Asia.",
        ):
            story = {"title": "AI news", "passage": sentence}
            with self.subTest(sentence=sentence):
                with self.assertRaisesRegex(ValueError, "surrounding context"):
                    harvest.checked_draft(sentence, story)
                with self.assertRaises(ValueError):
                    harvest.review_lesson({"decision": "source_sentence", "evidence": sentence}, story)

    def test_conditional_price_keeps_its_context_through_review(self):
        allowance = "Friend's web chatbot will offer 50 free messages per month."
        price = "Beyond that, the software will cost $199 per month."
        article = {"title": "Friend's AI pendant costs $999", "source": "TechCrunch AI",
                   "description": "Friend is updating its AI pendant. " + allowance + " " + price}
        good = "Friend's web chatbot will cost $199 monthly after 50 free messages."

        def respond(key, prompt, stories, phase, schema):
            story = stories["1"]
            self.assertEqual(story["passage"], allowance + " " + price)
            if phase == "write_lessons":
                return {"1": {"kind": "editorial", "lessons": [
                    "Friend's web chatbot will cost $199 monthly.", good]}}
            self.assertEqual(story["candidates"], [good])
            self.assertEqual(story["source_id"], "S1:P3")
            return {"1": {"decision": "first", "evidence": story["source_id"]}}

        with patch.object(harvest, "request_rows", side_effect=respond) as request:
            self.assertEqual(harvest.summarize_all(None, [article]), [good])
        self.assertEqual(request.call_count, 2)

    def test_price_cannot_change_period_or_borrow_another_plans_amount(self):
        story = {"title": "Friend pendant for $999",
                 "passage": "Friend offers 50 free messages. Beyond that, the chatbot costs $199 per month."}
        for price in ("$199", "$199 annually", "$999 monthly"):
            with self.subTest(price=price), self.assertRaises(ValueError):
                harvest.checked_draft(f"Friend costs {price} after 50 free messages.", story)

    def test_unrelated_sentence_cannot_supply_price_context(self):
        lead = "Friend announced an AI assistant."
        story = {"title": "Friend", "passages": {
            1: lead, 2: "Beyond that, the software will cost $199 per month."}}
        self.assertEqual(harvest.choose_passage(story)["passage"], lead)

    def test_specific_ai_events_beat_opinion_and_background(self):
        for title, passages, expected in (
            ("AI pace-quitting in 2026", {
                1: "In 2026, a new breed of AI whistleblower emerged.",
                2: "Since February, at least 16 researchers and engineers left tech jobs, many warning about AI.",
                3: "I’m calling it pace-quitting and expect the trend to continue into 2027.",
            }, 2),
            ("Asia-Pacific ends 2026 on high cyber alert", {
                1: "More than 50 payment firms in China reportedly experienced AI-assisted attacks.",
                8: "The cyberattacks came amid mounting cybersecurity concerns across the Asia-Pacific region.",
            }, 1),
        ):
            with self.subTest(title=title):
                chosen = harvest.choose_passage({"title": title, "passages": passages})
                self.assertEqual(chosen["passage"], passages[expected])

    def test_publisher_passage_to_rendered_lesson(self):
        articles = [{"title": title, "description": passage, "source": "News", "editorial": True,
                     "url": f"https://example.org/{i}"} for i, (title, passage, *_) in enumerate(DEC4_EDITORIAL)]
        articles[1]["description"] = ("The AI industry has been reeling in the wake of Nvidia’s scandals, "
                                      "raising concerns about a bubble-popping moment for the economics of GPUs. "
                                      + articles[1]["description"])

        def respond(key, prompt, stories, phase, schema):
            self.assertEqual(list(stories), ["1", "2", "3"])
            replies = {}
            for story_id, evidence in stories.items():
                _, passage, bad, good = DEC4_EDITORIAL[int(story_id) - 1]
                self.assertEqual(evidence["passage"], passage)
                if phase == "write_lessons":
                    replies[story_id] = {"kind": "editorial", "lessons": [bad, good]}
                else:
                    self.assertEqual(evidence["candidates"], [good])
                    replies[story_id] = {"decision": "first", "evidence": passage}
            return replies

        with patch.object(harvest, "request_rows", side_effect=respond) as request:
            actual = harvest.summarize_all(None, articles, headline_fallback=True)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(actual, [case[3] for case in DEC4_EDITORIAL])
        for a, lesson in zip(articles, actual):
            self.assertIn(f'<a href="{a["url"]}">NEWS:</a> {lesson}', harvest.build_html([a | {"summary": lesson}]))

    def test_measured_benchmark_result_beats_a_general_intro(self):
        story = {"title": "Our debugging benchmark", "passages": {
            1: "Our debugging benchmark produced surprising results.",
            2: "Studio led the field with 10 passes out of 15 debugging trials."}}
        self.assertEqual(harvest.choose_passage(story)["passage"], story["passages"][2])

    def test_tutorial_intro_includes_the_task_before_the_steps(self):
        lead = ("In this guide, you’ll build a hiring kit. Ask AI to turn the job requirements "
                "into a scorecard. After the interview, AI checks your notes against it.")
        passages = harvest.source_passages(lead + "\nStep-by-step: Enter your notes.", section_heading="AI TRAINING")
        self.assertEqual(passages, [lead])

    def test_positive_review_still_preserves_deadlines_and_tutorial_roles(self):
        cases = [
            ("Muse Charm orders", "Meta just opened orders for its $299 Muse Charm, a handheld gadget, "
             "with Muse itself acting as the only checkout until the device reaches Meta stores Thursday.",
             "Meta opened orders for the $299 Muse Charm, purchasable only through the Muse checkout.",
             "Only Muse takes $299 Muse Charm orders until the device reaches Meta stores Thursday."),
            ("Next model delayed", "Dario Amodei proposed five rules while also revealing that Anthropic "
             "has delayed pretraining of its next model until at least January.",
             "CEO Dario Amodei announced a January-later model delay and five rules for frontier AI legislation.",
             "Anthropic has delayed pretraining of its next model until at least January."),
            ("How to build a hiring kit", "In this guide, you’ll build a hiring kit. "
             "After each interview, the AI checks your notes against the scorecard.",
             "Ask the hiring-kit AI to generate scorecards, job posts, and interview questions.",
             "After each interview, the AI checks your notes against the scorecard."),
            ("ChatGPT’s updated voices", "In this guide, you’ll try ChatGPT’s new voices, hear two voices "
             "read the same short passage, and check whether a spoken correction reaches the final answer.",
             "Ask ChatGPT to try its new voices, compare readings, and test spoken corrections.",
             "Try ChatGPT’s new voices and check whether a spoken correction reaches the final answer."),
        ]
        for title, passage, draft, expected in cases:
            with self.subTest(title=title):
                evidence = {"title": title, "passage": passage}
                self.assertEqual(harvest.reviewed_wording(draft, evidence), expected)
                self.assertLessEqual(len(expected.split()), 16)

    def test_repair_does_not_remove_conditions_or_create_a_publisher_claim(self):
        evidence = {"title": "New product orders",
                    "passage": "The only checkout until Thursday is available only in the pilot region."}
        self.assertIsNone(harvest.reviewed_wording("Customers can order only from the company.", evidence))
        evidence = {"title": "Speech guide", "passage": "In this guide, you’ll try voice input if available."}
        self.assertIsNone(harvest.reviewed_wording("Ask the assistant to try voice input.", evidence))
        ordinary = "Ask the assistant to play the sample."
        evidence["passage"] = "Open the tutorial and ask the assistant to play the sample."
        self.assertEqual(harvest.reviewed_wording(ordinary, evidence), ordinary)

    def test_existing_access_and_planned_expansion_are_distinct(self):
        evidence = {"passage": DEC4_EDITORIAL[0][1], "title": DEC4_EDITORIAL[0][0]}
        for bad in ("Emergent will open its advertising service to outside businesses.",
                    "Emergent plans to expand advertising but guarantees outside businesses access.",
                    "Emergent currently offers advertising tools to outside businesses.",
                    "Emergent customers still have access to the advertising tools."):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                harvest.checked_draft(bad, evidence)
        current = "Emergent’s advertising tools are initially limited to businesses using its platform."
        self.assertEqual(harvest.checked_draft(current, evidence), current)

    def test_risk_qualification_needs_attribution_and_current_scope(self):
        evidence = {"passage": DEC4_EDITORIAL[2][1], "title": DEC4_EDITORIAL[2][0]}
        for bad in ("Anthropic found an encryption weakness that poses no threat to anyone.",
                    "Researchers say the encryption weakness poses no risk to deployed systems.",
                    "The encryption weakness poses no threat to systems in use today.",
                    "Anthropic says quantum encryption threatens systems in use today."):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                harvest.checked_draft(bad, evidence)


class ReleaseReplayTests(unittest.TestCase):
    def replay(self, cases, articles=None):
        if articles is None:
            articles = [{"source": "Example", "title": title, "description": title + " — " + quote,
                         "url": f"https://example.org/{i}", "editorial": True}
                        for i, (_, title, quote, *_) in enumerate(cases, 1)]

        def response(client, prompt, stories, name, shape):
            if name == "write_lessons":
                for key, evidence in stories.items():
                    case = cases[int(key) - 1]
                    self.assertNotEqual(case[0], "Vanta")
                    self.assertIn(case[2], evidence["passage"])
                return {k: {"kind": "editorial", "lessons": [cases[int(k)-1][6], cases[int(k)-1][5]]}
                        for k in stories}
            for key, evidence in stories.items():
                self.assertEqual(evidence["candidates"], [cases[int(key) - 1][5]])
            return accept_first(stories)

        with patch.object(harvest, "request_rows", side_effect=response) as request:
            actual = harvest.summarize_all(None, articles, headline_fallback=True)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(actual, [case[5] for case in cases])
        self.assertEqual(sum(bool(x and x.startswith("Headline: ")) for x in actual), 0)
        kept = [{**a, "summary": result} for a, result in zip(articles, actual) if result]
        rendered = harvest.build_html(kept)
        for a in kept:
            self.assertLessEqual(len(a["summary"].split()), 16)
            self.assertIn(f'href="{a["url"]}"', rendered)
        return actual

    def test_december_digest(self):
        self.replay(DECEMBER)

    def test_original_digest(self):
        self.replay(ORIGINAL)

    def test_gemini_measurements_can_stand_separately(self):
        passage = "Gemini 4 Live cuts " + DECEMBER[2][2]
        for lesson in ("Initial audio latency for Gemini 4 Live is 0.39 seconds.",
                       "Gemini 4 Live costs roughly $0.023 per active audio minute."):
            harvest.validate_lesson({"passage": 1, "takeaway": lesson}, [passage])
        for bad in ("Gemini 4 Live has 0.39 seconds audio latency.",
                    "Gemini 4 Live has 0.39 milliseconds initial audio latency.",
                    "Gemini 4 Live costs $0.023 per active audio minute.",
                    "Gemini 4 Live costs roughly $0.023 per minute."):
            with self.assertRaises(ValueError):
                harvest.validate_lesson({"passage": 1, "takeaway": bad}, [passage])

    def test_explicit_alias_is_carried_into_the_reviewed_lesson(self):
        evidence = {"title": "Atlas keeps its developer tools", "passage":
                    "The agreement keeps Studio models available in Bright Desk (formerly Atlas)."}
        self.assertEqual(harvest.checked_draft("Developers retain Studio models in Bright Desk.", evidence),
                         "Developers retain Studio models in Bright Desk (formerly Atlas).")

    def test_clipped_measurement_keeps_its_initial_scope(self):
        evidence = {"title": "New speech system", "passage":
                    "Voice Studio cuts initial audio latency to 0.39 seconds—faster than its predecessor."}
        self.assertEqual(harvest.checked_draft(harvest.source_alternative(evidence), evidence),
                         "Voice Studio cuts initial audio latency to 0.39 seconds.")

    def test_scope_and_pace_survive_shortening_a_publisher_advisory(self):
        evidence = {"title": "NSA issues advisory", "passage":
                    "The National Security Agency on Wednesday told owners, operators and vendors of national "
                    "security systems to speed up their move to post-quantum cryptography immediately."}
        result = harvest.checked_draft(harvest.source_alternative(evidence), evidence)
        self.assertEqual(result, "NSA told owners, operators and vendors of national security systems to "
                                 "accelerate post-quantum cryptography migration immediately.")
        self.assertEqual(len(result.split()), 16)

    def test_exact_measurements_keep_conditions_and_attribution(self):
        title = "Acme Studio speeds up speech"
        lead = "Acme Studio cuts median audio latency to 1.4 seconds"
        tail = "—two times faster than its predecessor"
        def quote(text):
            return harvest.direct_measurement({"title": title, "passage": text})
        self.assertEqual(quote(lead + tail + "."), "“" + lead + ".”")
        for text in (lead + tail + " on a single benchmark.", lead + tail + " according to Acme.",
                     lead + tail + "—only on paid plans.", "Acme claims " + lead + tail + ".",
                     lead.replace("1.4 seconds", "about 1.4 seconds") + tail + "."):
            self.assertIsNone(quote(text))

    def test_promotion_or_failed_review_cannot_unlock_a_measurement(self):
        passage = "Acme Studio cuts median audio latency to 1.4 seconds—two times faster than its predecessor."
        article = {"title": "Acme Studio speeds up speech", "description": passage, "source": "Example"}
        rows = {"1": {"kind": "editorial", "lessons": [passage.split("—")[0] + "."]}}
        for verdict in ({"1": {"decision": "promotion", "evidence": ""}}, {}, {"1": False}):
            with patch.object(harvest, "request_rows", side_effect=[rows, verdict]):
                self.assertEqual(harvest.summarize_all(None, [article]), [None])

    def test_near_duplicate_scope_requires_unambiguous_source_usage(self):
        lesson = "Check the duplicate fraction before deployment."
        self.assertEqual(harvest.preserve_duplicate_scope(lesson, "What fraction are near-duplicates?"),
                         "Check the near-duplicate fraction before deployment.")
        self.assertEqual(harvest.preserve_duplicate_scope(lesson, "Check duplicates and near-duplicates."), lesson)

    def test_passive_proposal_needs_the_named_speaker(self):
        evidence = {"passage": DECEMBER[1][2], "title": DECEMBER[1][1]}
        with self.assertRaisesRegex(ValueError, "proponent"):
            harvest.checked_draft("Legislation would pause advanced AI and ban superintelligence.", evidence)

    def test_nonimperative_advisory_still_needs_its_audience(self):
        _, title, passage, _, kind, _, _ = DECEMBER[3]
        with self.assertRaisesRegex(ValueError, "systems"):
            harvest.checked_draft("NSA advised faster post-quantum migration.",
                                  {"passage": passage, "title": title, "kind": kind, "anchors": ["post-quantum"]})

    def test_recorded_live_sierra_drafts_cannot_be_published(self):
        evidence = {"title": ORIGINAL[0][1], "passage": ORIGINAL[0][2], "number": 6}
        for draft in (
            "Sierra said its outcome-based pricing model doubled run-rate revenue to $400 million within five months.",
            "Sierra reported outcome-based pricing drove run-rate revenue up to $400 million within five months.",
        ):
            with self.subTest(draft=draft), self.assertRaisesRegex(ValueError, "causal strength"):
                harvest.checked_draft(draft, evidence)

    def test_reported_contribution_requires_the_reporting_verb(self):
        with self.assertRaisesRegex(ValueError, "attribution"):
            harvest.validate_lesson({"passage": 1, "takeaway":
                "Outcome-based pricing helped double Sierra’s run-rate revenue."}, [ORIGINAL[0][2]])

    def test_keeps_quoted_proposal_separate_from_preceding_report(self):
        passages = harvest.source_passages('Other countries are developing AI. “We should pause,” the senator said.')
        self.assertEqual(len(passages), 2)
        self.assertEqual(passages[1], '“We should pause,” the senator said.')


class RateLimitTests(unittest.TestCase):
    def test_groq_request(self):
        reply = completion("ok")
        with patch("requests.post", return_value=http_response(200, reply)) as post, patch("time.sleep"):
            result = harvest.chat_complete("test-only", harvest.HARVEST_MODEL, [])
        self.assertEqual(result, reply)
        post.assert_called_once_with(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer test-only"},
            json={"model": harvest.HARVEST_MODEL, "messages": [], "max_completion_tokens": 2048,
                  "temperature": 0, "reasoning_effort": "low"},
            timeout=60, allow_redirects=False,
        )

    def test_provider_errors_log_only_status_and_stop(self):
        for status, reason in [(302, "unavailable"), (402, "unavailable"), (429, "rate-limited")]:
            with self.subTest(status=status):
                reply = http_response(status, {"message": "private diagnostic"})
                with patch("requests.post", return_value=reply) as post, patch("time.sleep"):
                    with contextlib.redirect_stdout(io.StringIO()) as log:
                        with self.assertRaisesRegex(RuntimeError, reason):
                            harvest.chat_complete("test-only", harvest.HARVEST_MODEL, [])
                self.assertIn(f"HTTP {status}", log.getvalue())
                self.assertNotIn("private diagnostic", log.getvalue())
                self.assertNotIn("test-only", log.getvalue())
                post.assert_called_once()
                reply.json.assert_not_called()

    def test_transport_error_is_redacted(self):
        error = harvest.requests.ConnectionError("private diagnostic")
        with patch("requests.post", side_effect=error) as post, patch("time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "^Provider unavailable$"):
                harvest.chat_complete("test-only", harvest.HARVEST_MODEL, [])
        post.assert_called_once()

    def test_gap_clears_one_request_per_second(self):
        self.assertGreaterEqual(MIN_REQUEST_GAP, 2.0)

def completion(text):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}


def http_response(status, data):
    response = Mock(status_code=status)
    response.json.return_value = data
    return response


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
            body = rss if url == harvest.FEEDS["TechCrunch AI"]["feed"] else empty_rss
            return stream_feed(body)

        generation_replies = Mock(side_effect=replies)

        def respond(url, *, headers, json, timeout, allow_redirects):
            self.assertEqual(url, harvest.GROQ_CHAT_URL)
            self.assertEqual(headers["Authorization"], "Bearer test-only")
            self.assertEqual(json["model"], harvest.HARVEST_MODEL)
            self.assertEqual(json["response_format"]["type"], "json_schema")
            schema = json["response_format"]["json_schema"]
            self.assertIs(schema["strict"], True)
            self.assertEqual(schema["schema"]["type"], "object")
            self.assertFalse(allow_redirects)
            reply = generation_replies()
            if isinstance(reply, int):
                return http_response(reply, {"message": "private diagnostic"})
            return http_response(200, reply)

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
                    stack.enter_context(patch("requests.post", side_effect=respond))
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
                                with patch.dict(os.environ, {"GROQ_API_KEY": "test-only",
                                                            "HARVEST_DELIVERY_FILE": str(delivery)}, clear=True):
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
                        if any(isinstance(reply, int) for reply in replies):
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
        self.assertEqual(self.run_harvest([429]), 1)

    @staticmethod
    def drafts():
        return completion(json.dumps({
            "1": {"kind": "editorial", "lessons": ["A supported source about inference memory."]},
            "2": {"kind": "editorial", "lessons": ["A different source about robot actuators."]},
        }))

    def test_review_outage_uses_headlines(self):
        self.assertEqual(self.run_harvest([self.drafts(), 503]), 2)

    def test_promotions_and_unclassified_malformed_rows_send_nothing(self):
        reply = completion('{"1":{"kind":"promotion","lessons":[]},"2":{}}')
        self.assertEqual(self.run_harvest([reply], all_skipped=True), 1)

    def test_delivery_and_preview(self):
        for options in ({}, {"partial": True}, {"preview": True}, {"prepared": True}):
            with self.subTest(options=options):
                replies = [self.drafts(), completion(json.dumps({
                    "1": {"decision": "first", "evidence": "A supported source about inference memory."},
                    "2": {"decision": "first", "evidence": "A different source about robot actuators."},
                }))]
                self.assertEqual(self.run_harvest(replies, **options), 2)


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
        context = self.smtp.call_args.kwargs["context"]
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)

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
