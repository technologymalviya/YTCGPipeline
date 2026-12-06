#!/usr/bin/env python3
"""
Cluster API Server
A RESTful API for analyzing and serving trending news clusters based on output.json
"""

import json
import os
import logging
import math
import re
import requests
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Set, Tuple
from functools import wraps
from urllib.parse import urljoin
from collections import defaultdict

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

# Configuration
OUTPUT_FILE = "output.json"
TRENDING_CLUSTER_FILE = "trending_cluster.json"
GITHUB_RAW_BASE_URL = "https://raw.githubusercontent.com/technologymalviya/YTCGPipeline/main/"
GITHUB_REQUEST_TIMEOUT = 10  # seconds
DEFAULT_PORT = 5000
DEFAULT_HOST = "0.0.0.0"
CACHE_TIMEOUT = 0  # Caching disabled: always serve fresh response

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Cache container kept for compatibility, but caching is disabled by requirement.
cache = {
    'data': None,
    'timestamp': None,
    'clusters': None
}


def load_output_json() -> Dict[str, Any]:
    """Load and parse the output.json file (fresh load, no cache)."""
    try:
        # Load fresh data
        if not os.path.exists(OUTPUT_FILE):
            logger.error(f"{OUTPUT_FILE} not found")
            return None
        
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"Loaded {OUTPUT_FILE} successfully (fresh)")
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {OUTPUT_FILE}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error loading {OUTPUT_FILE}: {e}")
        return None


def calculate_trend_score(section: Dict[str, Any], videos: List[Dict[str, Any]]) -> float:
    """
    Calculate trend score for a cluster based on multiple factors.
    
    Factors considered:
    - Video count (higher is better)
    - Total views (engagement)
    - Total likes (engagement quality)
    - Recency (newer content scores higher)
    - View-to-like ratio (engagement rate)
    """
    if not videos:
        return 0.0
    
    video_count = len(videos)
    total_views = sum(v.get('views', 0) for v in videos)
    total_likes = sum(v.get('likes', 0) for v in videos)
    
    # Calculate recency score (newer videos get higher scores)
    now = datetime.now(timezone.utc)
    recency_scores = []
    for video in videos:
        published_at = video.get('publishedAt', '')
        try:
            pub_date = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
            hours_old = (now - pub_date).total_seconds() / 3600
            # Exponential decay: newer = higher score
            recency_score = max(0, 100 * (0.95 ** hours_old))
            recency_scores.append(recency_score)
        except (ValueError, AttributeError):
            recency_scores.append(0)
    
    avg_recency = sum(recency_scores) / len(recency_scores) if recency_scores else 0
    
    # Calculate engagement rate
    engagement_rate = (total_likes / total_views * 100) if total_views > 0 else 0
    
    # Calculate trending velocity (views per video)
    velocity = total_views / video_count if video_count > 0 else 0
    
    # Weighted trend score formula
    # - 40% total views (log scale)
    # - 20% velocity (views per video, log scale)
    # - 25% recency
    # - 10% engagement rate
    # - 5% video count
    
    video_count_score = min(100, video_count * 3.7)  # 27 videos = ~100 points
    views_score = min(100, math.log10(max(1, total_views)) * 10)
    engagement_score = min(100, engagement_rate * 10)
    velocity_score = min(100, math.log10(max(1, velocity)) * 20)
    
    # Views, pace, and freshness decide the order. Raw video count is only a tie-break
    # so a large low-interest bucket cannot outrank a story people are actually watching.
    trend_score = (
        views_score * 0.40 +
        velocity_score * 0.20 +
        avg_recency * 0.25 +
        engagement_score * 0.10 +
        video_count_score * 0.05
    )
    
    return round(trend_score, 1)


def generate_cluster_title(videos: List[Dict[str, Any]], default_title: str = "Unknown") -> str:
    """
    Auto-generate short, news-style headline for cluster based on video content.
    
    Creates human-readable, short titles by:
    - Extracting most frequent meaningful words from TOP-VIEWED videos only
    - Preferring nouns (names, places, events)
    - Strongly weighting by video views to prioritize trending content
    - Formatting as news-style headline
    
    Args:
        videos: List of video dictionaries with 'title' and 'views' fields
        default_title: Fallback title if generation fails
    
    Returns:
        Short, news-style headline string (2-4 words max)
    """
    if not videos:
        return default_title
    
    # Sort by views and focus on top videos (where the real trending content is)
    sorted_videos = sorted(videos, key=lambda v: v.get('views', 0), reverse=True)
    # Only use top 15 videos or videos with at least 10% of max views
    max_views = sorted_videos[0].get('views', 1) if sorted_videos else 1
    threshold_views = max_views * 0.05  # 5% of top video views
    
    # Filter to high-performing videos only
    top_videos = [v for v in sorted_videos[:15] if v.get('views', 0) >= threshold_views]
    if not top_videos:
        top_videos = sorted_videos[:5]  # Fallback to at least top 5
    
    # Common stop words to filter out (English and Hindi transliterations)
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
        'video', 'news', 'live', 'latest', 'breaking', 'today', 'update', 'hindi',
        'exclusive', 'full', 'new', 'big', 'बड़ी', 'ताजा', 'खबर', 'न्यूज़',
        'में', 'को', 'की', 'का', 'के', 'से', 'ने', 'है', 'हैं', 'था', 'थी',
        'पर', 'और', 'या', 'बड़ा', 'मध्य', 'प्रदेश', 'madhya', 'pradesh',
        'ibc24', 'news24', 'mp24', 'mp', 'cg', 'india'
    }
    
    # Collect all words from titles weighted by video views
    word_info = {}  # {lowercase: {'weighted_count': float, 'capitalized_count': int, 'sample': str}}
    
    # Calculate max views for normalization (from top videos only)
    max_views = max((v.get('views', 0) for v in top_videos), default=1)
    if max_views == 0:
        max_views = 1
    
    for video in top_videos:  # Only process top-performing videos
        title = video.get('title', '')
        if not title:
            continue
        
        # Weight by views: videos with more views contribute MORE to word frequency
        # Use SQUARED log scale to make high-view videos MUCH more influential
        # This ensures words from viral content dominate the headline
        views = video.get('views', 0)
        log_weight = math.log(views + 1) / math.log(max_views + 1) if max_views > 0 else 0.1
        # Square the weight to make differences more pronounced
        # E.g., 26K views (weight ~1.0) vs 3K views (weight ~0.6) becomes 1.0 vs 0.36
        view_weight = log_weight ** 2
        # Ensure minimum weight so all videos contribute something
        view_weight = max(view_weight, 0.05)
        
        # Split on common delimiters
        words = title.replace('|', ' ').replace(':', ' ').replace('-', ' ').replace('...', ' ').split()
        
        for word in words:
            # Remove punctuation and hashtags but keep the word
            cleaned = word.strip('.,!?;()[]{}"\'-')
            # Remove # from beginning of word (hashtags)
            cleaned = cleaned.lstrip('#')
            if not cleaned:
                continue
            
            cleaned_lower = cleaned.lower()
            
            # Skip if empty, too short, or is a stop word
            if len(cleaned_lower) < 3 or cleaned_lower in stop_words:
                continue
            
            # Skip if it's all numbers
            if cleaned.isdigit():
                continue
            
            # Track word info
            if cleaned_lower not in word_info:
                word_info[cleaned_lower] = {
                    'weighted_count': 0.0,
                    'capitalized_count': 0,
                    'sample': cleaned
                }
            
            word_info[cleaned_lower]['weighted_count'] += view_weight
            
            # Check if word starts with capital (likely proper noun)
            if cleaned[0].isupper():
                word_info[cleaned_lower]['capitalized_count'] += 1
                # Prefer capitalized version as sample
                word_info[cleaned_lower]['sample'] = cleaned
    
    if not word_info:
        return default_title
    
    # Score words: prefer frequently occurring + capitalized words (proper nouns)
    # with emphasis on high-view videos
    scored_words = []
    for word_lower, info in word_info.items():
        # Base score on weighted frequency (accounts for video views)
        # This is the PRIMARY factor - words from high-view videos get higher base scores
        score = info['weighted_count']
        
        # Apply MULTIPLIERS for proper nouns and English words
        # This way, the view weighting remains dominant
        multiplier = 1.0
        
        # Boost multiplier if it's often capitalized (likely a proper noun - name, place, event)
        if info['capitalized_count'] >= 1:  # Appears capitalized at least once
            multiplier *= 2.0  # 2x multiplier for proper nouns (was +15 additive)
        
        # Boost multiplier for English words (likely names/places in transliteration)
        if word_lower.isascii() and word_lower.isalpha():
            multiplier *= 1.5  # 1.5x multiplier for English words (was +8 additive)
        
        final_score = score * multiplier
        scored_words.append((info['sample'], final_score, info['weighted_count']))
    
    # Sort by score (highest first)
    scored_words.sort(key=lambda x: x[1], reverse=True)
    
    # Build short, news-style headline from top scored words (max 2-3 words)
    top_words = []
    for word, score, weighted_count in scored_words[:8]:  # Look at top 8 candidates
        # Must have meaningful weight to be included
        if weighted_count >= 0.5:  # Lowered threshold for weighted count
            top_words.append(word)
            
            # Keep it short: max 2-3 words for news-style headline
            if len(top_words) >= 2:
                break
    
    if top_words:
        # Create short, news-style headline (2-3 words max)
        generated_title = ' '.join(top_words[:3])
        # Remove any remaining # characters (shouldn't happen, but safety check)
        generated_title = generated_title.replace('#', '')
        logger.debug(f"Generated headline: '{generated_title}' from {len(videos)} videos")
        return generated_title
    
    return default_title


def normalize_text_for_clustering(text: str) -> str:
    """Normalize text for similarity comparison."""
    if not text:
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove special characters but keep spaces
    text = re.sub(r'[^\w\s]', ' ', text)
    # Remove extra whitespace
    text = ' '.join(text.split())
    return text


def extract_significant_words(text: str) -> Set[str]:
    """
    Extract significant words from text for similarity comparison.
    Filters out stop words and short words.
    """
    if not text:
        return set()
    
    normalized = normalize_text_for_clustering(text)
    
    # Common stop words to filter out
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
        'video', 'news', 'live', 'latest', 'breaking', 'today', 'update', 'hindi',
        'exclusive', 'full', 'new', 'big', 'mp', 'cg', 'india', 'news18', 'ndtv',
        'ibc24', 'breaking', 'top', 'news', 'latest', 'update', 'live', 'today',
        'में', 'को', 'की', 'का', 'के', 'से', 'ने', 'है', 'हैं', 'था', 'थी',
        'पर', 'और', 'या', 'बड़ा', 'मध्य', 'प्रदेश', 'madhya', 'pradesh'
    }
    
    words = normalized.split()
    # Filter: min 3 chars, not stop word, not all digits
    significant = {
        word for word in words
        if len(word) >= 3 and word not in stop_words and not word.isdigit()
    }
    
    return significant


def calculate_text_similarity(text1: str, text2: str) -> float:
    """
    Calculate Jaccard similarity between two texts based on significant words.
    Returns a value between 0.0 (no similarity) and 1.0 (identical).
    """
    words1 = extract_significant_words(text1)
    words2 = extract_significant_words(text2)
    
    if not words1 or not words2:
        return 0.0
    
    # Jaccard similarity: intersection / union
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    if union == 0:
        return 0.0
    
    return intersection / union


def group_similar_videos(videos: List[Dict[str, Any]], similarity_threshold: float = 0.3, min_cluster_size: int = 4) -> List[List[Dict[str, Any]]]:
    """
    Group videos into clusters based on content similarity.
    
    Uses a greedy clustering approach with transitive similarity:
    1. For each video, find all videos with similarity >= threshold
    2. Merge clusters that have overlapping videos (transitive closure)
    3. Only keep clusters with at least min_cluster_size videos
    
    Args:
        videos: List of video dictionaries with 'title' and optionally 'description'
        similarity_threshold: Minimum similarity (0.0-1.0) to consider videos similar
        min_cluster_size: Minimum number of videos required to form a cluster
    
    Returns:
        List of video clusters (each cluster is a list of videos)
    """
    if not videos:
        return []
    
    logger.info(f"Grouping {len(videos)} videos into similar clusters (threshold={similarity_threshold}, min_size={min_cluster_size})")
    
    # Combine title and description for comparison
    video_texts = []
    for video in videos:
        title = video.get('title', '')
        description = video.get('description', '')
        combined_text = f"{title} {description}".strip()
        video_texts.append(combined_text)
    
    # Build similarity graph: for each video, find all similar videos
    similarity_graph = defaultdict(set)
    for i in range(len(videos)):
        for j in range(i + 1, len(videos)):
            similarity = calculate_text_similarity(video_texts[i], video_texts[j])
            if similarity >= similarity_threshold:
                similarity_graph[i].add(j)
                similarity_graph[j].add(i)
    
    # Find connected components using BFS (transitive similarity)
    visited = set()
    components = []
    
    def bfs(start_idx):
        """Find all connected videos starting from start_idx."""
        component = set()
        queue = [start_idx]
        visited.add(start_idx)
        component.add(start_idx)
        
        while queue:
            current = queue.pop(0)
            for neighbor in similarity_graph.get(current, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        
        return component
    
    # Find all connected components
    for i in range(len(videos)):
        if i not in visited:
            component = bfs(i)
            if len(component) >= min_cluster_size:
                cluster_videos = [videos[idx] for idx in component]
                components.append(cluster_videos)
                logger.debug(f"Created cluster with {len(cluster_videos)} similar videos (similarity >= {similarity_threshold})")
    
    logger.info(f"Created {len(components)} clusters from {len(videos)} videos (min_size={min_cluster_size})")
    return components


def is_pse_related_video(video: Dict[str, Any]) -> bool:
    """
    Check if a video is related to Public Sector Exams (PSE).
    
    As a Public Sector Exam expert, identifies videos about:
    
    1. **Exams**: Government job exams (UPSC, SSC, Bank PO, Railway, Police, Teacher, etc.)
       - Exam notifications, admit cards, results, recruitment
       - Exam preparation, syllabus, dates
    
    2. **Policy**: New rules, schemes, bills, acts
       - Education policy, new schemes, government bills
    
    3. **Person**: Appointments, resignations of key officials
       - RBI Governor, Chief Ministers, Secretaries, IAS/IPS officers
    
    4. **Place**: Summits, international visits, meetings
       - G20, BRICS, international conferences
    
    5. **Program**: Government missions, campaigns
       - PM Gati Shakti, Swachh Bharat, Digital India
    
    6. **Performance**: Rankings, indices, reports
       - GDP growth, economic reports, state rankings
    
    Excludes false positives like traffic accidents with "train" keyword.
    """
    title = video.get('title', '').lower()
    description = video.get('description', '').lower()
    text = f"{title} {description}"
    
    # Exclusion keywords - if these appear, it's likely NOT a PSE video
    exclusion_keywords = [
        'accident', 'हादसा', 'दुर्घटना', 'crash', 'collision',
        'train accident', 'ट्रेन हादसा', 'railway accident',
        'crime', 'murder', 'हत्या', 'अपराध',  # Crime news (unless related to policy/person)
        'viral video', 'dance performance', 'music video', 'entertainment'  # Entertainment content
    ]
    
    # Check exclusions first
    for exclusion in exclusion_keywords:
        if exclusion in text:
            # Only exclude if it's clearly a traffic/accident/crime/entertainment context
            # Allow if it's clearly about policy/person/exam/performance report
            if any(keyword in text for keyword in ['policy', 'scheme', 'appointment', 'exam', 'recruitment', 'gdp', 'economic', 'report', 'नीति', 'योजना', 'नियुक्ति', 'परीक्षा', 'भर्ती', 'रिपोर्ट']):
                continue  # It's about policy/person/exam/performance, not accident/crime/entertainment
            return False  # It's an accident/crime/entertainment, not PSE
    
    # ========== 1. EXAM-RELATED KEYWORDS ==========
    # Strong indicators - exam names and specific terms
    exam_keywords = [
        # Major exam names
        'upsc', 'ssc cgl', 'ssc chsl', 'ssc mts', 'ssc gd',
        'bank po', 'bank clerk', 'ibps', 'sbi po', 'sbi clerk', 'rbi',
        'rrb ntpc', 'rrb je', 'rrb alp', 'rrb exam',
        'police recruitment', 'police bharti', 'police exam',
        'teacher recruitment', 'teacher bharti', 'teacher exam',
        'vyapam', 'mppsc', 'cgpsc', 'uppsc', 'bpsc', 'jpsc',
        'nda', 'cds', 'afcat',
        'lic exam', 'nicl', 'gicl', 'uiicl',
        'post office exam', 'postal exam', 'gds exam',
        'judiciary exam', 'judge exam', 'civil judge exam',
        'aai exam', 'airport authority exam',
        # Exam-specific terms
        'exam notification', 'exam result', 'exam admit card', 'exam date',
        'recruitment notification', 'vacancy notification',
        'admit card', 'hall ticket', 'call letter',
        'merit list', 'cut off', 'cutoff',
        'syllabus', 'exam pattern',
        # Hindi exam indicators
        'सरकारी परीक्षा', 'परीक्षा नोटिफिकेशन', 'परीक्षा रिजल्ट',
        'परीक्षा एडमिट कार्ड', 'परीक्षा तिथि',
        'यूपीएससी', 'एसएससी', 'बैंक पीओ', 'रेलवे भर्ती', 'रेलवे परीक्षा',
        'पुलिस भर्ती', 'पुलिस परीक्षा',
        'शिक्षक भर्ती', 'शिक्षक परीक्षा',
        'व्यापम', 'एमपीपीएससी', 'सीजीपीएससी',
        'मेरिट लिस्ट', 'कट ऑफ', 'सिलेबस'
    ]
    
    # ========== 2. POLICY KEYWORDS ==========
    policy_keywords = [
        # English
        'new policy', 'government policy', 'national policy',
        'education policy', 'health policy', 'agriculture policy',
        'scheme', 'government scheme', 'new scheme', 'central scheme',
        'bill', 'government bill', 'new bill', 'parliament bill',
        'act', 'new act', 'amendment', 'law', 'legislation',
        'yojana', 'pradhan mantri', 'pm scheme',
        # Hindi
        'नीति', 'नई नीति', 'सरकारी नीति', 'राष्ट्रीय नीति',
        'शिक्षा नीति', 'स्वास्थ्य नीति', 'कृषि नीति',
        'योजना', 'सरकारी योजना', 'नई योजना', 'केंद्रीय योजना',
        'बिल', 'सरकारी बिल', 'नया बिल', 'संसद बिल',
        'अधिनियम', 'नया अधिनियम', 'संशोधन', 'कानून', 'विधान',
        'प्रधानमंत्री योजना', 'पीएम योजना'
    ]
    
    # ========== 3. PERSON KEYWORDS (Appointments/Resignations) ==========
    person_keywords = [
        # English
        'appointment', 'new appointment', 'appointed', 'appointed as',
        'resignation', 'resigned', 'resigns',
        'governor', 'rbi governor', 'new governor',
        'chief minister', 'cm', 'new cm',
        'secretary', 'chief secretary', 'new secretary',
        'ias', 'ips', 'ifs', 'irs', 'officer',
        'cabinet minister', 'union minister', 'minister',
        'chairman', 'director', 'ceo',
        # Hindi
        'नियुक्ति', 'नई नियुक्ति', 'नियुक्त', 'नियुक्त किया',
        'इस्तीफा', 'इस्तीफा दिया', 'इस्तीफा दे दिया',
        'गवर्नर', 'आरबीआई गवर्नर', 'नया गवर्नर',
        'मुख्यमंत्री', 'सीएम', 'नया सीएम',
        'सचिव', 'मुख्य सचिव', 'नया सचिव',
        'आईएएस', 'आईपीएस', 'आईएफएस', 'आईआरएस', 'अधिकारी',
        'कैबिनेट मंत्री', 'केंद्रीय मंत्री', 'मंत्री',
        'अध्यक्ष', 'निदेशक'
    ]
    
    # ========== 4. PLACE KEYWORDS (Summits/International Visits) ==========
    place_keywords = [
        # English
        'summit', 'g20', 'g-20', 'brics', 'saarc',
        'international summit', 'global summit',
        'international visit', 'state visit', 'official visit',
        'conference', 'international conference', 'global conference',
        'meeting', 'bilateral meeting', 'multilateral meeting',
        'dialogue', 'strategic dialogue',
        # Hindi
        'शिखर सम्मेलन', 'सम्मेलन', 'अंतर्राष्ट्रीय सम्मेलन',
        'अंतर्राष्ट्रीय यात्रा', 'राजकीय यात्रा',
        'बैठक', 'द्विपक्षीय बैठक', 'बहुपक्षीय बैठक',
        'संवाद', 'रणनीतिक संवाद'
    ]
    
    # ========== 5. PROGRAM KEYWORDS (Govt Missions/Campaigns) ==========
    program_keywords = [
        # English
        'mission', 'government mission', 'national mission',
        'campaign', 'government campaign', 'national campaign',
        'abhiyan', 'yojana',
        'gati shakti', 'pm gati shakti',
        'swachh bharat', 'clean india',
        'digital india', 'make in india',
        'atmanirbhar bharat', 'self-reliant india',
        'smart city', 'amrut',
        # Hindi
        'मिशन', 'सरकारी मिशन', 'राष्ट्रीय मिशन',
        'अभियान', 'सरकारी अभियान', 'राष्ट्रीय अभियान',
        'गति शक्ति', 'पीएम गति शक्ति',
        'स्वच्छ भारत', 'डिजिटल इंडिया',
        'आत्मनिर्भर भारत', 'स्मार्ट सिटी'
    ]
    
    # ========== 6. PERFORMANCE KEYWORDS (Rankings/Reports) ==========
    performance_keywords = [
        # English
        'ranking', 'rank', 'ranked', 'global ranking',
        'index', 'gdp', 'gdp growth', 'economic growth',
        'report', 'government report', 'annual report',
        'survey', 'government survey', 'economic survey',
        'growth rate', 'development index', 'human development',
        'ease of doing business', 'corruption index',
        'performance', 'economic performance',
        # Hindi
        'रैंकिंग', 'रैंक', 'वैश्विक रैंकिंग',
        'सूचकांक', 'जीडीपी', 'जीडीपी वृद्धि', 'आर्थिक वृद्धि',
        'रिपोर्ट', 'सरकारी रिपोर्ट', 'वार्षिक रिपोर्ट',
        'सर्वेक्षण', 'सरकारी सर्वेक्षण', 'आर्थिक सर्वेक्षण',
        'वृद्धि दर', 'विकास सूचकांक', 'मानव विकास',
        'आर्थिक प्रदर्शन'
    ]
    
    # Combine all PSE-related keywords
    all_pse_keywords = exam_keywords + policy_keywords + person_keywords + place_keywords + program_keywords + performance_keywords
    
    # Check if any PSE keyword is present
    for keyword in all_pse_keywords:
        if keyword in text:
            return True
    
    # Medium indicators - need context
    medium_pse_keywords = [
        'government job', 'sarkari naukri', 'govt job',
        'सरकारी नौकरी', 'सरकारी भर्ती',
        'भर्ती सूचना', 'रिक्तियां', 'वैकेंसी',
        'railway', 'rrb'  # Railway/RRB - but exclude if accident context
    ]
    
    # Check medium indicators - require additional context
    for keyword in medium_pse_keywords:
        if keyword in text:
            # Additional context words that confirm it's PSE-related
            context_words = [
                'exam', 'notification', 'result', 'admit', 'recruitment',
                'vacancy', 'syllabus', 'merit', 'cutoff',
                'परीक्षा', 'नोटिफिकेशन', 'रिजल्ट', 'एडमिट', 'भर्ती',
                'वैकेंसी', 'सिलेबस', 'मेरिट'
            ]
            # If any context word is present, it's PSE-related
            if any(ctx in text for ctx in context_words):
                return True
    
    return False


_CG_MOVIE_RELEASE_PATTERN = re.compile(
    r"movie release|film release|new movie|upcoming movie|official trailer|"
    r"movie trailer|film trailer|first look|poster launch|"
    r"cgfilm|cg film|chhattisgarhi film|chhattisgarhi movie|"
    r"ट्रेलर|टीजर|फिल्म रिलीज|मूवी रिलीज|नई फिल्म|छत्तीसगढ़ी फिल्म|छत्तीसगढ़ की फिल्म"
)
_MOVIE_SONG_ONLY_PATTERN = re.compile(r"(?<![a-z0-9])(?:geet|song|jukebox|audio)(?![a-z0-9])|गीत|जुकबॉक्स")
_MOVIE_RELEASE_WORD_PATTERN = re.compile(r"trailer|teaser|release|official|ट्रेलर|टीजर|रिलीज|फिल्म|movie")
_FILM_CITY_PATTERN = re.compile(r"film city|फिल्म सिटी|chitrotpala")


def is_new_cg_movie_release(video: Dict[str, Any]) -> bool:
    """True for a new Chhattisgarh movie release, trailer, or teaser.

    National film interviews and film-city news are not releases. Song and
    jukebox uploads are not releases unless the title also says trailer or release.
    """
    from generate_json import _region_title_text, video_mentions_chhattisgarh

    title = video.get("title") or ""
    text = _region_title_text(title)
    channel = (video.get("channelTitle") or "").lower()
    if _FILM_CITY_PATTERN.search(text) and not _MOVIE_RELEASE_WORD_PATTERN.search(text):
        return False
    song_only = _MOVIE_SONG_ONLY_PATTERN.search(text) and not re.search(
        r"trailer|teaser|release|ट्रेलर|रिलीज", text
    )
    if song_only:
        return False
    film_channel = any(name in channel for name in ("cgfilm", "cg film", "sundrani film"))
    has_release = _CG_MOVIE_RELEASE_PATTERN.search(text) is not None
    channel_release = film_channel and _MOVIE_RELEASE_WORD_PATTERN.search(text) is not None
    if not has_release and not channel_release:
        return False
    return video_mentions_chhattisgarh(title) or "cgfilm" in text or "cg film" in text or film_channel


_SONG_TITLE_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:song|songs|geet|lokgeet|jukebox|bhajan|gana)(?![a-z0-9])|"
    r"गीत|गाना|जुकबॉक्स|भजन|लोकगीत|सुवा गीत|सुवा"
)
_SONG_CHANNEL_PATTERN = re.compile(r"lokgeet|bhakti|sundrani|jukebox|geet")


def is_song_video(video: Dict[str, Any]) -> bool:
    """True for a Chhattisgarh or Madhya Pradesh song, geet, or jukebox upload.

    Movie trailers stay in New Movie Release. A music-channel upload counts
    even when the title does not say song.
    """
    from generate_json import _region_title_text

    if is_new_cg_movie_release(video):
        return False
    title = _region_title_text(video.get("title") or "")
    channel = (video.get("channelTitle") or "").lower()
    if _SONG_TITLE_PATTERN.search(title):
        return True
    return _SONG_CHANNEL_PATTERN.search(channel) is not None and not _FILM_CITY_PATTERN.search(title)


_CM_TITLE_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:cm|chief minister)(?![a-z0-9])|"
    r"(?<![\u0900-\u097F])(?:मुख्यमंत्री|सीएम)(?![\u0900-\u097F])"
)
_OTHER_STATE_CM_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:yogi|dhami|stalin|mamata|kejriwal)(?![a-z0-9])|"
    r"(?<![\u0900-\u097F])(?:योगी|धामी|स्टालिन|ममता|केजरीवाल)(?![\u0900-\u097F])"
)


def is_cm_video(video: Dict[str, Any]) -> bool:
    """True when the headline is about the Chhattisgarh or Madhya Pradesh chief minister."""
    from generate_json import (
        _region_title_text,
        video_mentions_chhattisgarh,
        video_mentions_madhya_pradesh,
    )

    title = video.get("title") or ""
    text = _region_title_text(title)
    if not _CM_TITLE_PATTERN.search(text):
        return False
    if _OTHER_STATE_CM_PATTERN.search(text) and not (
        video_mentions_chhattisgarh(title) or video_mentions_madhya_pradesh(title)
    ):
        return False
    return True


def is_movie_related_video(video: Dict[str, Any]) -> bool:
    """
    Check if a video is explicitly about movies (releases, trailers, movie news).
    
    Only includes videos that explicitly talk about movies, such as:
    - "Chhattisgarh movie", "new movie trailer", "movie release"
    - Movie-specific content: trailers, teasers, songs, reviews
    - Movie announcements and promotions
    
    Excludes casual mentions of movie-related terms in non-movie contexts.
    """
    title = video.get('title', '').lower()
    description = video.get('description', '').lower()
    text = f"{title} {description}"
    
    # Exclusion keywords - if these appear without movie context, exclude
    exclusion_keywords = [
        'accident', 'crime', 'murder', 'traffic', 'weather', 'news update',
        'exam', 'recruitment', 'job', 'government', 'policy', 'scheme'
    ]
    
    # Check exclusions first (unless there's strong movie context)
    has_strong_movie_context = False
    
    # Strong movie indicators - these must be present
    strong_movie_phrases = [
        # Explicit movie release/announcement phrases
        'movie release', 'film release', 'movie launch', 'film launch',
        'movie announcement', 'film announcement', 'new movie', 'upcoming movie',
        # Movie content phrases
        'movie trailer', 'film trailer', 'trailer launch', 'movie teaser', 'film teaser',
        'teaser launch', 'first look', 'poster launch', 'movie poster', 'film poster',
        'movie song', 'film song', 'movie music', 'film music',
        'movie review', 'film review', 'movie rating', 'film rating',
        'box office', 'movie collection', 'film collection',
        # Movie promotion phrases
        'movie promotion', 'film promotion', 'movie interview', 'film interview',
        'movie press conference', 'film press conference',
        # Release date phrases
        'movie release date', 'film release date', 'release date announced',
        # Hindi explicit movie phrases
        'फिल्म रिलीज', 'मूवी रिलीज', 'नई फिल्म', 'आगामी फिल्म',
        'फिल्म लॉन्च', 'मूवी लॉन्च', 'फिल्म की घोषणा', 'मूवी की घोषणा',
        'फिल्म ट्रेलर', 'मूवी ट्रेलर', 'ट्रेलर लॉन्च', 'फिल्म टीजर', 'मूवी टीजर',
        'फर्स्ट लुक', 'पोस्टर लॉन्च', 'फिल्म पोस्टर', 'मूवी पोस्टर',
        'फिल्म सॉन्ग', 'मूवी सॉन्ग', 'फिल्म रिव्यू', 'मूवी रिव्यू',
        'बॉक्स ऑफिस', 'फिल्म कलेक्शन', 'मूवी कलेक्शन',
        'फिल्म प्रमोशन', 'मूवी प्रमोशन', 'फिल्म इंटरव्यू', 'मूवी इंटरव्यू',
        'रिलीज डेट', 'फिल्म रिलीज डेट', 'मूवी रिलीज डेट',
        # Industry-specific terms (only when clearly about movies)
        'bollywood movie', 'hollywood movie', 'tollywood movie', 'kollywood movie',
        'बॉलीवुड फिल्म', 'हॉलीवुड फिल्म',
        # Movie-specific terms
        'sequel', 'prequel', 'remake', 'reboot', 'blockbuster movie', 'hit movie',
        'ब्लॉकबस्टर फिल्म', 'हिट फिल्म', 'सुपरहिट फिल्म'
    ]
    
    # Check for strong movie phrases
    for phrase in strong_movie_phrases:
        if phrase in text:
            has_strong_movie_context = True
            break
    
    # Pattern: "[Place/Name] movie" or "[Place/Name] film" (e.g., "Chhattisgarh movie")
    import re
    place_movie_patterns = [
        r'\w+\s+movie',  # e.g., "chhattisgarh movie", "new movie"
        r'\w+\s+film',   # e.g., "bollywood film"
        r'मूवी',         # Hindi "movie"
        r'फिल्म'         # Hindi "film"
    ]
    
    for pattern in place_movie_patterns:
        if re.search(pattern, text):
            # Make sure it's not just a casual mention
            # Check if it's part of a movie-related phrase
            if any(movie_word in text for movie_word in ['movie', 'film', 'फिल्म', 'मूवी', 'trailer', 'ट्रेलर', 'release', 'रिलीज']):
                has_strong_movie_context = True
                break
    
    # If we have strong movie context, return True
    if has_strong_movie_context:
        # Double-check: exclude if it's clearly about something else
        for exclusion in exclusion_keywords:
            if exclusion in text:
                # Only exclude if there's no movie-specific context
                if not any(movie_word in text for movie_word in ['trailer', 'teaser', 'release', 'ट्रेलर', 'रिलीज', 'फिल्म', 'मूवी']):
                    return False
        return True
    
    return False


def is_festival_related_video(video: Dict[str, Any]) -> bool:
    """
    Check if a video is related to festivals (religious, cultural, regional).
    
    Identifies videos about:
    - Festival celebrations (Diwali, Holi, Eid, Christmas, Dussehra, Navratri, etc.)
    - Festival preparations, decorations, events
    - Festival-related news and updates
    - Regional and cultural festivals
    """
    title = video.get('title', '').lower()
    description = video.get('description', '').lower()
    text = f"{title} {description}"
    
    # Exclusion keywords - if these appear without festival context, exclude
    exclusion_keywords = [
        'accident', 'crime', 'murder', 'traffic', 'exam', 'recruitment',
        'job', 'government policy', 'movie trailer', 'film release'
    ]
    
    # Strong festival indicators (specific festival names)
    specific_festival_keywords = [
        # Major festivals (English)
        'diwali', 'deepavali', 'holi', 'eid', 'eid-ul-fitr', 'eid-ul-adha',
        'christmas', 'dussehra', 'navratri',
        'durga puja', 'ram navami', 'janmashtami', 'krishna janmashtami',
        'ganesh chaturthi', 'ganpati', 'raksha bandhan', 'rakhi',
        'karva chauth', 'karwa chauth', 'bhai dooj', 'bhai phota',
        'onam', 'pongal', 'baisakhi', 'vaisakhi', 'lohri',
        'makara sankranti', 'sankranti', 'ugadi', 'gudi padwa',
        'mahashivratri', 'shivratri', 'ramzan', 'ramadan',
        'easter', 'good friday', 'new year', 'republic day', 'independence day',
        'chhath puja', 'chhath', 'teej', 'gangaur',
        'basant panchami', 'saraswati puja', 'guru nanak jayanti', 'gurpurab',
        # Hindi festival names
        'दिवाली', 'दीपावली', 'होली', 'ईद', 'ईद-उल-फित्र', 'ईद-उल-अज़हा',
        'क्रिसमस', 'दशहरा', 'दुर्गा पूजा', 'नवरात्रि', 'राम नवमी',
        'जन्माष्टमी', 'कृष्ण जन्माष्टमी', 'गणेश चतुर्थी', 'गणपति',
        'रक्षा बंधन', 'राखी', 'करवा चौथ', 'भाई दूज', 'भाई फोटा',
        'ओणम', 'पोंगल', 'बैसाखी', 'वैसाखी', 'लोहड़ी',
        'मकर संक्रांति', 'संक्रांति', 'उगादि', 'गुड़ी पड़वा',
        'महाशिवरात्रि', 'शिवरात्रि', 'रमजान', 'रमदान',
        'छठ पूजा', 'छठ', 'तीज', 'गणगौर',
        'बसंत पंचमी', 'सरस्वती पूजा', 'गुरु नानक जयंती', 'गुरुपर्व'
    ]
    
    # Festival-related activity terms (must be combined with festival context)
    festival_activity_keywords = [
        'festival celebration', 'festival preparation',
        'festival decoration', 'festival event', 'festival news',
        'festival update', 'festival special', 'festival wishes',
        'festival greeting', 'festival message',
        'त्योहार समारोह', 'त्योहार तैयारी',
        'त्योहार सजावट', 'त्योहार कार्यक्रम', 'त्योहार समाचार',
        'त्योहार अपडेट', 'त्योहार विशेष', 'त्योहार शुभकामनाएं',
        'त्योहार बधाई', 'त्योहार संदेश'
    ]
    
    # Festival activities
    festival_activity_terms = [
        'puja', 'aarti', 'prayer', 'worship', 'celebration',
        'decoration', 'rangoli', 'diya', 'lamp', 'candle',
        'fireworks', 'crackers', 'sweets', 'sweet', 'mithai',
        'पूजा', 'आरती', 'प्रार्थना', 'समारोह',
        'सजावट', 'रंगोली', 'दीया', 'दीप', 'मोमबत्ती',
        'आतिशबाजी', 'पटाखे', 'मिठाई'
    ]
    
    # Check for specific festival names first (strongest indicator)
    has_specific_festival = False
    for keyword in specific_festival_keywords:
        if keyword in text:
            has_specific_festival = True
            break
    
    # Check for festival activity phrases
    has_festival_activity = False
    for keyword in festival_activity_keywords:
        if keyword in text:
            has_festival_activity = True
            break
    
    # Check for standalone "festival" word (but exclude building/road names)
    has_festival_word = 'festival' in text or 'त्योहार' in text
    # Exclude if it's likely a building/road name (followed by hall, road, street, etc.)
    if has_festival_word:
        import re
        # Pattern: "festival" followed by hall/road/street/building (not a real festival)
        if re.search(r'festival\s+(hall|road|street|building|complex|center|centre)', text):
            has_festival_word = False
        # Also check if it's combined with activity terms
        if has_festival_word and any(activity in text for activity in festival_activity_terms):
            has_festival_activity = True
    
    # Check if we have festival context
    has_festival_context = has_specific_festival or has_festival_activity or (has_festival_word and any(activity in text for activity in festival_activity_terms))
    
    # If we have festival context, return True (unless it's clearly excluded)
    if has_festival_context:
        # Double-check: exclude if it's clearly about something else
        for exclusion in exclusion_keywords:
            if exclusion in text:
                # Only exclude if there's no festival-specific context
                if not any(fest_word in text for fest_word in ['festival', 'त्योहार', 'celebration', 'समारोह', 'puja', 'पूजा']):
                    return False
        return True
    
    return False


def _video_dedupe_key(video: Dict[str, Any]) -> str:
    """Stable key for deduplicating video entries (cross-section / cross-cluster)."""
    vid = video.get('videoId')
    if vid:
        return f"id:{vid}"
    title = (video.get('title') or '')[:200]
    pub = video.get('publishedAt') or ''
    return f"fallback:{title}|{pub}"


def dedupe_videos_by_video_id(videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep first occurrence per videoId (or fallback key); preserves order."""
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for v in videos:
        key = _video_dedupe_key(v)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


# City topics. State names are not cities. "durg" must not match "durga".
_CITY_TOPICS = (
    ("Raipur", ("raipur", "रायपुर")),
    ("Bhilai", ("bhilai", "भिलाई")),
    ("Durg", ("durg", "दुर्ग")),
    ("Bilaspur", ("bilaspur", "बिलासपुर")),
    ("Raigarh", ("raigarh", "रायगढ़")),
    ("Korba", ("korba", "कोरबा")),
    ("Jagdalpur", ("jagdalpur", "जगदलपुर")),
    ("Bastar", ("bastar", "बस्तर")),
    ("Rajnandgaon", ("rajnandgaon", "राजनांदगांव", "राजनांदगाँव", "राजनंदगांव")),
    ("Ambikapur", ("ambikapur", "अंबिकापुर")),
    ("Dhamtari", ("dhamtari", "धमतरी")),
    ("Kanker", ("kanker", "कांकेर")),
    ("Dantewada", ("dantewada", "दंतेवाड़ा", "दंतेवाडा")),
    ("Mahasamund", ("mahasamund", "महासमुंद")),
    ("Janjgir", ("janjgir", "जांजगीर")),
    ("Kawardha", ("kawardha", "कवर्धा")),
    ("Bemetara", ("bemetara", "बेमेतरा")),
    ("Gariaband", ("gariaband", "gariyaband", "गरियाबंद")),
    ("Surguja", ("surguja", "सरगुजा")),
    ("Kondagaon", ("kondagaon", "कोंडागांव")),
    ("Sukma", ("sukma", "सुकमा")),
    ("Mungeli", ("mungeli", "मुंगेली")),
    ("Bhatapara", ("bhatapara", "भाटापारा")),
    ("Dongargarh", ("dongargarh", "डोंगरगढ़")),
    ("Rajim", ("rajim", "राजिम")),
    ("Khairagarh", ("khairagarh", "खैरागढ़")),
    ("Bhopal", ("bhopal", "भोपाल")),
    ("Indore", ("indore", "इंदौर", "इन्दौर")),
    ("Jabalpur", ("jabalpur", "जबलपुर")),
    ("Gwalior", ("gwalior", "ग्वालियर")),
    ("Ujjain", ("ujjain", "उज्जैन")),
    ("Rewa", ("rewa", "रीवा")),
    ("Satna", ("satna", "सतना")),
    ("Ratlam", ("ratlam", "रतलाम")),
    ("Dewas", ("dewas", "देवास")),
    ("Khandwa", ("khandwa", "खंडवा")),
    ("Chhindwara", ("chhindwara", "छिंदवाड़ा")),
    ("Burhanpur", ("burhanpur", "बुरहानपुर")),
    ("Singrauli", ("singrauli", "सिंगरौली")),
    ("Shahdol", ("shahdol", "शहडोल")),
    ("Katni", ("katni", "कटनी")),
    ("Shivpuri", ("shivpuri", "शिवपुरी")),
    ("Betul", ("betul", "बैतूल")),
    ("Balaghat", ("balaghat", "बालाघाट")),
    ("Chhatarpur", ("chhatarpur", "छतरपुर")),
    ("Tikamgarh", ("tikamgarh", "टीकमगढ़")),
    ("Khargone", ("khargone", "खरगोन")),
)
_CITY_MATCH_PATTERNS = None


def _city_match_patterns():
    """Compile city names once, with word boundaries so Durga is not Durg."""
    global _CITY_MATCH_PATTERNS
    if _CITY_MATCH_PATTERNS is None:
        from generate_json import _region_term_pattern
        _CITY_MATCH_PATTERNS = [
            (name, _region_term_pattern(terms)) for name, terms in _CITY_TOPICS
        ]
    return _CITY_MATCH_PATTERNS


def extract_city_news_clusters(videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group news whose title names a Chhattisgarh or Madhya Pradesh city.

    One topic per city, and only when at least three headlines name it.
    A headline can sit in every city it names. The channel name and the
    description are ignored, because those repeat the station's home city.
    """
    from generate_json import _region_title_text

    location_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    patterns = _city_match_patterns()

    for video in videos:
        text = _region_title_text(video.get("title") or "")
        if not text:
            continue
        for location, pattern in patterns:
            if pattern.search(text):
                location_buckets[location].append(video)

    clusters: List[Dict[str, Any]] = []
    for location, raw_items in location_buckets.items():
        items = dedupe_videos_by_video_id(raw_items)
        if len(items) < 3:
            continue

        total_views = sum(v.get('views', 0) for v in items)
        total_likes = sum(v.get('likes', 0) for v in items)
        engagement_rate = round((total_likes / total_views * 100), 2) if total_views > 0 else 0
        trending_velocity = round(total_views / len(items), 1) if items else 0
        trend_score = calculate_trend_score({'section': location}, items)

        latest_update = None
        for item in items:
            published_at = item.get('publishedAt')
            if published_at:
                try:
                    pub_date = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
                    if not latest_update or pub_date > latest_update:
                        latest_update = pub_date
                except (ValueError, AttributeError):
                    pass
        latest_update_str = latest_update.isoformat().replace('+00:00', 'Z') if latest_update else None

        clusters.append({
            'clusterId': f"location-{location.lower()}",
            'topic': location,
            'originalCategory': 'General',
            'videoCount': len(items),
            'trendScore': trend_score,
            'latestUpdateAt': latest_update_str,
            'totalViews': total_views,
            'totalLikes': total_likes,
            'engagementRate': engagement_rate,
            'trendingVelocity': trending_velocity,
            'videos': sorted(items, key=lambda v: v.get('views', 0), reverse=True),
        })

    if clusters:
        logger.info(f"Created {len(clusters)} city-news clusters (3+ videos per city)")
    return clusters


def video_trending_score(video: Dict[str, Any]) -> float:
    """How trending one video is, before any topic filter is applied.

    Views carry most of the weight. Recency lifts a fresh clip. Likes are a small check
    that people engaged, not only that the video exists.
    """
    views = max(0, int(video.get('views') or 0))
    likes = max(0, int(video.get('likes') or 0))
    recency = 0.0
    published_at = video.get('publishedAt') or ''
    try:
        published = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
        hours_old = max(0.0, (datetime.now(timezone.utc) - published).total_seconds() / 3600)
        recency = 100 * (0.95 ** min(hours_old, 96))
    except (ValueError, AttributeError):
        recency = 0.0
    view_score = min(100.0, math.log10(views + 1) * 22)
    engagement = (likes / views * 100) if views else 0.0
    engagement_score = min(100.0, engagement * 8)
    return view_score * 0.55 + recency * 0.35 + engagement_score * 0.10


def select_actually_trending_videos(videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep videos that are actually trending. Topic filters run only on this set."""
    if len(videos) <= 8:
        return videos
    scored = [(video_trending_score(video), video) for video in videos]
    values = sorted(score for score, _ in scored)
    # 60th percentile: the stronger 40% is what counts as trending.
    cutoff = values[int(len(values) * 0.60)]
    kept = [video for score, video in scored if score >= cutoff and score > 0]
    if len(kept) < 8:
        ranked = sorted(scored, key=lambda item: item[0], reverse=True)
        kept = [video for _, video in ranked[:max(8, len(videos) // 3)]]
    logger.info(
        f"Trending gate kept {len(kept)} of {len(videos)} videos before topic filters (cutoff={cutoff:.1f})"
    )
    return kept


def _named_cluster(cluster_id: str, topic: str, videos: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build one trending cluster from an already chosen set of videos."""
    items = dedupe_videos_by_video_id(videos)
    total_views = sum(v.get("views", 0) for v in items)
    total_likes = sum(v.get("likes", 0) for v in items)
    engagement_rate = round((total_likes / total_views * 100), 2) if total_views > 0 else 0
    trending_velocity = round(total_views / len(items), 1) if items else 0
    latest_update = None
    for item in items:
        published_at = item.get("publishedAt")
        if not published_at:
            continue
        try:
            published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            continue
        if not latest_update or published > latest_update:
            latest_update = published
    genres = [v.get("genre", "General") for v in items]
    most_common_genre = max(set(genres), key=genres.count) if genres else "General"
    return {
        "clusterId": cluster_id,
        "topic": topic,
        "originalCategory": most_common_genre,
        "videoCount": len(items),
        "trendScore": calculate_trend_score({"section": topic}, items),
        "latestUpdateAt": latest_update.isoformat().replace("+00:00", "Z") if latest_update else None,
        "totalViews": total_views,
        "totalLikes": total_likes,
        "engagementRate": engagement_rate,
        "trendingVelocity": trending_velocity,
        "videos": items,
    }


_WEATHER_TITLE_PATTERN = re.compile(
    r"weather|forecast|rainfall|cyclone|heat\s*wave|cold\s*wave|\bimd\b|"
    r"मौसम|बारिश|वर्षा|तूफान|चक्रवात|ओलावृष्टि|आंधी|बाढ़|तापमान|मौसम विभाग",
    re.IGNORECASE,
)
_TRENDING_TOPIC_STOPWORDS = {
    "the", "and", "for", "with", "from", "this", "that", "video", "news", "live",
    "latest", "breaking", "today", "update", "hindi", "official", "full", "new",
    "big", "में", "की", "का", "के", "से", "और", "पर", "को", "ने", "है", "हैं",
    "खबर", "न्यूज", "न्यूज़", "आज", "लाइव", "बड़ी", "बड़ा", "ताजा", "देखें",
    "छत्तीसगढ़", "छत्तीसगढ", "मध्य", "प्रदेश", "मध्यप्रदेश", "chhattisgarh",
    "madhya", "pradesh", "india", "cg", "mp", "समाचार",
    "कर", "हुई", "हुआ", "रहा", "रही", "रहे", "गया", "गई", "गए", "क्यों", "लिए",
    "दिया", "किया", "होगा", "होगी", "वाले", "वाला", "वाली", "नहीं", "यहां", "यहाँ",
    "वहां", "वहाँ", "जब", "तब", "फिर", "अब", "जो", "तो", "भी", "ही", "तक", "यह",
    "ये", "वो", "वह", "एक", "बाद", "साथ", "केंद्र",
    "लेकर", "करने", "shorts", "mpcg",
    "जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त",
    "सितंबर", "सितम्बर", "अक्टूबर", "नवंबर", "नवम्बर", "दिसंबर", "दिसम्बर",
}


def extract_weather_cluster(videos: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """One Weather topic, and only videos whose headline is about the weather."""
    from generate_json import _region_title_text

    matched = []
    for video in videos:
        text = _region_title_text(video.get("title") or "")
        if text and _WEATHER_TITLE_PATTERN.search(text):
            matched.append(video)
    matched = dedupe_videos_by_video_id(matched)
    if not matched:
        return None
    logger.info(f"Created Weather cluster with {len(matched)} videos")
    return _named_cluster("weather", "Weather", matched)


def extract_trending_topic_clusters(videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group a trending headline that several videos share into its own topic.

    A video is used once, for the shared word that appears in the most headlines.
    City names and generic news words are not topics of their own.
    """
    from generate_json import _region_title_text

    city_tokens = {term.lower() for _, terms in _CITY_TOPICS for term in terms}
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for video in videos:
        text = _region_title_text(video.get("title") or "")
        tokens = set(re.findall(r"[a-z0-9]{4,}|[\u0900-\u097F]{4,}", text))
        for token in tokens:
            if token.isdigit() or re.fullmatch(r"20\d\d", token):
                continue
            if token in _TRENDING_TOPIC_STOPWORDS or token in city_tokens:
                continue
            buckets[token].append(video)

    ranked = sorted(buckets.items(), key=lambda item: len(item[1]), reverse=True)
    used: Set[str] = set()
    clusters: List[Dict[str, Any]] = []
    for token, raw_items in ranked:
        items = [
            video for video in dedupe_videos_by_video_id(raw_items)
            if _video_dedupe_key(video) not in used
        ]
        if len(items) < 3:
            continue
        # A word that is just the station name is not a topic.
        brand_hits = sum(1 for video in items if token in (video.get("channelTitle") or "").lower())
        if brand_hits >= max(2, len(items) // 2):
            continue
        channels = {(video.get("channelTitle") or "").strip() for video in items}
        channels.discard("")
        if channels and len(channels) < 2:
            continue
        for video in items:
            used.add(_video_dedupe_key(video))
        label = token.title() if re.search(r"[a-z]", token) else token
        cluster_id = re.sub(r"[^\w]+", "-", token).strip("-") or "topic"
        clusters.append(_named_cluster(f"topic-{cluster_id}", label, items))
    if clusters:
        logger.info(f"Created {len(clusters)} trending topic clusters")
    return clusters


def extract_clusters(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract clusters from output.json based on content similarity.
    
    Groups similar videos across all sections and only creates clusters
    with 4+ similar videos. Also creates dedicated clusters for:
    - New Chhattisgarh movie releases, songs, and chief minister stories
    - All Chhattisgarh and All Madhya Pradesh
    - Public Sector Exam (PSE)
    - Festival (festival celebrations, preparations, events)
    """
    from generate_json import is_catalog_video, video_feed_states

    clusters = []
    
    # Education, Vlog, Food, Movie, Darshan, Katha, and Kids stay on their own tabs. They are not
    # news and they are not part of All Chhattisgarh or All Madhya Pradesh.
    private_sections = {"Education", "Vlog", "Food", "Movie", "Darshan", "Katha", "Kids"}
    all_videos = []
    sections = data.get('sections', [])
    
    for section in sections:
        if section.get('section') in private_sections:
            continue
        items = section.get('items', [])
        all_videos.extend(item for item in items if not is_catalog_video(item))

    all_videos = dedupe_videos_by_video_id(all_videos)
    # Group cities and weather before the view gate and before PSE. Both of
    # those steps were keeping local headlines out of their own topic.
    news_for_places = [
        video for video in all_videos
        if not is_new_cg_movie_release(video) and not is_song_video(video)
    ]
    city_news_clusters = extract_city_news_clusters(news_for_places)
    weather_cluster = extract_weather_cluster(news_for_places)
    movie_videos = [video for video in all_videos if is_new_cg_movie_release(video)]
    song_videos = [video for video in all_videos if is_song_video(video)]
    cm_videos = [video for video in all_videos if is_cm_video(video)]
    cg_videos = [video for video in all_videos if "cg" in video_feed_states(video.get("title") or "")]
    mp_videos = [video for video in all_videos if "mp" in video_feed_states(video.get("title") or "")]
    special_keys = {_video_dedupe_key(video) for video in movie_videos + song_videos}

    all_videos = select_actually_trending_videos(all_videos)
    all_videos = [video for video in all_videos if _video_dedupe_key(video) not in special_keys]
    weather_keys = set()
    if weather_cluster:
        weather_keys = {_video_dedupe_key(video) for video in weather_cluster.get("videos", [])}
    trending_topic_clusters = extract_trending_topic_clusters([
        video for video in all_videos
        if _video_dedupe_key(video) not in weather_keys
        and not is_new_cg_movie_release(video)
        and not is_song_video(video)
    ])
    trending_topic_keys = {
        _video_dedupe_key(video)
        for cluster in trending_topic_clusters
        for video in cluster.get("videos", [])
    }
    
    if not all_videos and not movie_videos and not song_videos and not cg_videos and not mp_videos:
        logger.info("No videos found in data")
        return []
    
    logger.info(f"Processing {len(all_videos)} total videos for content-based clustering")
    
    # Separate PSE, Movie, Festival, and other videos
    pse_videos = []
    festival_videos = []
    other_videos = []
    
    claimed_keys = weather_keys | trending_topic_keys
    for video in all_videos:
        if _video_dedupe_key(video) in claimed_keys:
            continue
        if is_pse_related_video(video):
            pse_videos.append(video)
        elif is_festival_related_video(video):
            festival_videos.append(video)
        else:
            other_videos.append(video)
    
    logger.info(
        f"Found {len(pse_videos)} PSE-related videos, {len(movie_videos)} new CG movie releases, "
        f"{len(song_videos)} songs, {len(cm_videos)} CM stories, "
        f"{len(cg_videos)} All Chhattisgarh, {len(mp_videos)} All Madhya Pradesh, "
        f"{len(festival_videos)} Festival-related videos, {len(other_videos)} other videos"
    )
    
    # Create PSE cluster if there are any PSE videos (no minimum size requirement)
    if pse_videos:
        # Sort PSE videos by views to get top ones
        pse_videos_sorted = sorted(pse_videos, key=lambda v: v.get('views', 0), reverse=True)
        
        # Calculate trend score for PSE cluster
        dummy_section = {'section': 'Public Sector Exam'}
        trend_score = calculate_trend_score(dummy_section, pse_videos)
        
        # Find latest update time
        latest_update = None
        for item in pse_videos:
            published_at = item.get('publishedAt')
            if published_at:
                try:
                    pub_date = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
                    if not latest_update or pub_date > latest_update:
                        latest_update = pub_date
                except (ValueError, AttributeError):
                    pass
        
        latest_update_str = latest_update.isoformat().replace('+00:00', 'Z') if latest_update else None
        
        # Calculate derived metrics
        total_views = sum(v.get('views', 0) for v in pse_videos)
        total_likes = sum(v.get('likes', 0) for v in pse_videos)
        engagement_rate = round((total_likes / total_views * 100), 2) if total_views > 0 else 0
        trending_velocity = round(total_views / len(pse_videos), 1) if pse_videos else 0
        
        # Determine most common genre from PSE videos
        genres = [v.get('genre', 'General') for v in pse_videos]
        most_common_genre = max(set(genres), key=genres.count) if genres else 'Jobs'
        
        pse_cluster = {
            'clusterId': 'public-sector-exam',
            'topic': 'Public Sector Exam',
            'originalCategory': most_common_genre,
            'videoCount': len(pse_videos),
            'trendScore': trend_score,
            'latestUpdateAt': latest_update_str,
            'totalViews': total_views,
            'totalLikes': total_likes,
            'engagementRate': engagement_rate,
            'trendingVelocity': trending_velocity,
            'videos': pse_videos  # Include full video data
        }
        
        clusters.append(pse_cluster)
        logger.info(f"Created PSE cluster with {len(pse_videos)} videos")
    
    # New CG movie releases are chosen from the full feed, before the trending gate,
    # so a fresh release with few views is not dropped.
    if movie_videos:
        clusters.append(_named_cluster("new-movie-release", "New Movie Release", movie_videos))
        logger.info(f"Created New Movie Release cluster with {len(movie_videos)} videos")

    if song_videos:
        clusters.append(_named_cluster("song", "Song", song_videos))
        logger.info(f"Created Song cluster with {len(song_videos)} videos")

    if cm_videos:
        clusters.append(_named_cluster("cm", "CM", cm_videos))
        logger.info(f"Created CM cluster with {len(cm_videos)} videos")

    if cg_videos:
        clusters.append(_named_cluster("all-chhattisgarh", "All Chhattisgarh", cg_videos))
    if mp_videos:
        clusters.append(_named_cluster("all-madhya-pradesh", "All Madhya Pradesh", mp_videos))
    logger.info(
        f"Created All Chhattisgarh ({len(cg_videos)}) and All Madhya Pradesh ({len(mp_videos)})"
    )
    
    # Create Festival cluster if there are any festival videos (no minimum size requirement)
    if festival_videos:
        # Sort festival videos by views to get top ones
        festival_videos_sorted = sorted(festival_videos, key=lambda v: v.get('views', 0), reverse=True)
        
        # Calculate trend score for Festival cluster
        dummy_section = {'section': 'Festival'}
        trend_score = calculate_trend_score(dummy_section, festival_videos)
        
        # Find latest update time
        latest_update = None
        for item in festival_videos:
            published_at = item.get('publishedAt')
            if published_at:
                try:
                    pub_date = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
                    if not latest_update or pub_date > latest_update:
                        latest_update = pub_date
                except (ValueError, AttributeError):
                    pass
        
        latest_update_str = latest_update.isoformat().replace('+00:00', 'Z') if latest_update else None
        
        # Calculate derived metrics
        total_views = sum(v.get('views', 0) for v in festival_videos)
        total_likes = sum(v.get('likes', 0) for v in festival_videos)
        engagement_rate = round((total_likes / total_views * 100), 2) if total_views > 0 else 0
        trending_velocity = round(total_views / len(festival_videos), 1) if festival_videos else 0
        
        # Determine most common genre from festival videos
        genres = [v.get('genre', 'General') for v in festival_videos]
        most_common_genre = max(set(genres), key=genres.count) if genres else 'General'
        
        festival_cluster = {
            'clusterId': 'festival',
            'topic': 'Festival',
            'originalCategory': most_common_genre,
            'videoCount': len(festival_videos),
            'trendScore': trend_score,
            'latestUpdateAt': latest_update_str,
            'totalViews': total_views,
            'totalLikes': total_likes,
            'engagementRate': engagement_rate,
            'trendingVelocity': trending_velocity,
            'videos': festival_videos  # Include full video data
        }
        
        clusters.append(festival_cluster)
        logger.info(f"Created Festival cluster with {len(festival_videos)} videos")
    
    # City topics were already built from the full feed. Drop those videos
    # from similarity grouping so the same city is not clustered twice.
    clusters.extend(city_news_clusters)
    if weather_cluster:
        clusters.append(weather_cluster)
    clusters.extend(trending_topic_clusters)
    city_video_keys = {
        _video_dedupe_key(v) for c in city_news_clusters for v in c.get('videos', [])
    }
    other_videos = [v for v in other_videos if _video_dedupe_key(v) not in city_video_keys]

    # Group similar videos from remaining other videos (only clusters with 4+ videos)
    video_clusters = group_similar_videos(other_videos, similarity_threshold=0.3, min_cluster_size=4)
    
    # Create cluster objects for each similar video group
    for cluster_idx, items in enumerate(video_clusters):
        if len(items) < 4:  # Skip clusters with less than 4 videos
            continue
        
        # Auto-generate cluster title from video content
        generated_title = generate_cluster_title(items, "Unknown")
        
        # Generate cluster ID from title
        cluster_id = re.sub(r'[^\w\s-]', '', generated_title.lower())
        cluster_id = re.sub(r'[-\s]+', '-', cluster_id).strip('-')
        if not cluster_id:
            cluster_id = f"cluster-{cluster_idx + 1}"
        
        # Calculate trend score
        # Create a dummy section for compatibility
        dummy_section = {'section': generated_title}
        trend_score = calculate_trend_score(dummy_section, items)
        
        # Find latest update time
        latest_update = None
        for item in items:
            published_at = item.get('publishedAt')
            if published_at:
                try:
                    pub_date = datetime.fromisoformat(published_at.replace('Z', '+00:00'))
                    if not latest_update or pub_date > latest_update:
                        latest_update = pub_date
                except (ValueError, AttributeError):
                    pass
        
        latest_update_str = latest_update.isoformat().replace('+00:00', 'Z') if latest_update else None
        
        # Calculate derived metrics
        total_views = sum(v.get('views', 0) for v in items)
        total_likes = sum(v.get('likes', 0) for v in items)
        engagement_rate = round((total_likes / total_views * 100), 2) if total_views > 0 else 0
        trending_velocity = round(total_views / len(items), 1) if items else 0
        
        # Determine most common genre from items
        genres = [v.get('genre', 'General') for v in items]
        most_common_genre = max(set(genres), key=genres.count) if genres else 'General'
        
        cluster = {
            'clusterId': cluster_id,
            'topic': generated_title,
            'originalCategory': most_common_genre,
            'videoCount': len(items),
            'trendScore': trend_score,
            'latestUpdateAt': latest_update_str,
            'totalViews': total_views,
            'totalLikes': total_likes,
            'engagementRate': engagement_rate,
            'trendingVelocity': trending_velocity,
            'videos': items  # Include full video data
        }
        
        clusters.append(cluster)
    
    reserved_ids = {
        'public-sector-exam', 'new-movie-release', 'song', 'cm', 'festival',
        'all-chhattisgarh', 'all-madhya-pradesh', 'weather',
    }
    pse_count = len([c for c in clusters if c.get('clusterId') == 'public-sector-exam'])
    movie_count = len([c for c in clusters if c.get('clusterId') == 'new-movie-release'])
    festival_count = len([c for c in clusters if c.get('clusterId') == 'festival'])
    location_count = len([c for c in clusters if str(c.get('clusterId', '')).startswith('location-')])
    content_count = len([
        c for c in clusters
        if c.get('clusterId') not in reserved_ids and not str(c.get('clusterId', '')).startswith('location-')
    ])
    
    logger.info(f"Extracted {len(clusters)} clusters ({pse_count} PSE + {movie_count} Movie + {festival_count} Festival + {location_count} city-news + {content_count} content-based clusters)")
    return clusters


def generate_trending_cluster_json(clusters: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate trending cluster JSON structure sorted by trend score.
    
    Creates clean, news-focused output with:
    - Short, human-readable titles
    - Every unique video in each cluster, highest views first
    - Essential metrics only
    
    Args:
        clusters: List of cluster dictionaries with metadata and videos
    
    Returns:
        Dictionary with 'generatedAt', 'clusterCount', and sorted 'clusters' list
    """
    # These categories stay at the top. The rest follow trend score.
    pinned_ids = ["new-movie-release", "song", "cm", "all-chhattisgarh", "all-madhya-pradesh", "weather"]
    pinned = [c for pin in pinned_ids for c in clusters if c.get("clusterId") == pin]
    rest = sorted(
        [c for c in clusters if c.get("clusterId") not in pinned_ids],
        key=lambda x: x["trendScore"],
        reverse=True,
    )
    sorted_clusters = pinned + rest
    
    # Create summary clusters with topVideos
    summary_clusters = []
    for cluster in sorted_clusters:
        # All videos by views, unique videoId (avoids duplicate IDs in trending JSON)
        videos = cluster.get('videos', []) or []
        if not videos:
            continue
        sorted_videos = sorted(videos, key=lambda v: v.get('views', 0), reverse=True)
        seen_keys: Set[str] = set()
        top_videos: List[Dict[str, Any]] = []
        for v in sorted_videos:
            k = _video_dedupe_key(v)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            top_videos.append(v)
        
        # Create clean video summaries with full fields from output.json
        top_video_summaries = []
        for index, video in enumerate(top_videos, start=1):
            video_summary = {
                'index': index,
                'videoId': video.get('videoId'),
                'title': video.get('title'),
                'description': video.get('description'),
                'channelTitle': video.get('channelTitle'),
                'publishedAt': video.get('publishedAt'),
                'thumbnail': video.get('thumbnail'),
                'durationSeconds': video.get('durationSeconds', 0),
                'durationFormatted': video.get('durationFormatted'),
                'views': video.get('views', 0),
                'likes': video.get('likes', 0),
                'videoType': video.get('videoType'),
                'genre': video.get('genre')
            }
            genre = video.get('genre')
            if genre in ("Crime", "Traffic"):
                video_summary["genre"] = "Negative"
            top_video_summaries.append(video_summary)
        
        if not top_video_summaries:
            continue
        # A topic with no videos is omitted so the client does not render an empty row.
        summary = {
            'clusterId': cluster.get('clusterId'),
            'topic': cluster.get('topic'),  # Auto-generated short headline
            'videoCount': len(top_video_summaries),
            'trendScore': cluster.get('trendScore'),
            'topVideos': top_video_summaries,
            'latestUpdateAt': cluster.get('latestUpdateAt')
        }
        summary_clusters.append(summary)
    
    trending_data = {
        'generatedAt': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        'clusterCount': len(summary_clusters),  # Changed from totalClusters
        'clusters': summary_clusters
    }
    
    return trending_data


def save_trending_cluster_json(trending_data: Dict[str, Any], filename: str = TRENDING_CLUSTER_FILE) -> bool:
    """
    Save trending cluster data to a JSON file.
    
    Args:
        trending_data: The trending cluster data to save
        filename: The filename to save to (default: trending_cluster.json)
    
    Returns:
        True if successful, False otherwise
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(trending_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved trending clusters to {filename}")
        return True
    except Exception as e:
        logger.error(f"Error saving trending clusters to {filename}: {e}")
        return False


def error_response(message: str, status_code: int = 400) -> tuple:
    """Create a standardized error response."""
    return jsonify({
        'success': False,
        'error': message,
        'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    }), status_code


def success_response(data: Any):
    """Create a standardized success response that must not be cached."""
    response = jsonify({
        'success': True,
        'data': data,
        'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    })
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


def require_data(f):
    """Decorator to ensure data is loaded before handling request."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        data = load_output_json()
        if not data:
            return error_response("Failed to load cluster data", 500)
        return f(data, *args, **kwargs)
    return decorated_function


# API Endpoints

@app.route('/')
def index():
    """API root endpoint with information."""
    return jsonify({
        'name': 'Cluster Trending API',
        'version': '1.0.0',
        'description': 'REST API for analyzing and serving trending news clusters',
        'endpoints': {
            'GET /api/clusters': 'Get all clusters',
            'GET /api/clusters/trending': 'Get clusters sorted by trend score',
            'GET /api/clusters/trending/top/<n>': 'Get top N trending clusters',
            'GET /api/clusters/<clusterId>': 'Get specific cluster by ID',
            'GET /api/clusters/filter?minScore=X': 'Get clusters with trend score >= X',
            'GET /api/data/output.json': 'Get raw output.json file',
            'GET /api/data/trending_cluster.json': 'Get trending clusters from GitHub',
            'GET /health': 'Health check endpoint'
        },
        'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    })


@app.route('/health')
def health():
    """Health check endpoint."""
    data = load_output_json()
    return jsonify({
        'status': 'healthy' if data else 'unhealthy',
        'dataLoaded': data is not None,
        'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    })


@app.route('/api/clusters', methods=['GET'])
@require_data
def get_all_clusters(data):
    """Get all clusters."""
    logger.info("GET /api/clusters")
    clusters = extract_clusters(data)
    
    # Remove video details for summary view
    summary_clusters = []
    for cluster in clusters:
        summary = {k: v for k, v in cluster.items() if k != 'videos'}
        summary_clusters.append(summary)
    
    return success_response(summary_clusters)


@app.route('/api/clusters/trending', methods=['GET'])
@require_data
def get_trending_clusters(data):
    """Get clusters sorted by trend score (descending)."""
    logger.info("GET /api/clusters/trending")
    clusters = extract_clusters(data)
    
    # Sort by trend score descending
    sorted_clusters = sorted(clusters, key=lambda x: x['trendScore'], reverse=True)
    
    # Remove video details for summary view
    summary_clusters = []
    for cluster in sorted_clusters:
        summary = {k: v for k, v in cluster.items() if k != 'videos'}
        summary_clusters.append(summary)
    
    return success_response(summary_clusters)


@app.route('/api/clusters/trending/top/<int:n>', methods=['GET'])
@require_data
def get_top_trending_clusters(data, n):
    """Get top N trending clusters."""
    logger.info(f"GET /api/clusters/trending/top/{n}")
    
    # Validate input
    if n < 1:
        return error_response("Parameter 'n' must be at least 1", 400)
    if n > 100:
        return error_response("Parameter 'n' cannot exceed 100", 400)
    
    clusters = extract_clusters(data)
    
    # Sort by trend score descending and take top N
    sorted_clusters = sorted(clusters, key=lambda x: x['trendScore'], reverse=True)
    top_clusters = sorted_clusters[:n]
    
    # Remove video details for summary view
    summary_clusters = []
    for cluster in top_clusters:
        summary = {k: v for k, v in cluster.items() if k != 'videos'}
        summary_clusters.append(summary)
    
    return success_response(summary_clusters)


@app.route('/api/clusters/<cluster_id>', methods=['GET'])
@require_data
def get_cluster_by_id(data, cluster_id):
    """Get specific cluster by ID."""
    logger.info(f"GET /api/clusters/{cluster_id}")
    clusters = extract_clusters(data)
    
    # Find cluster with matching ID
    for cluster in clusters:
        if cluster['clusterId'] == cluster_id:
            return success_response(cluster)
    
    return error_response(f"Cluster with ID '{cluster_id}' not found", 404)


@app.route('/api/clusters/filter', methods=['GET'])
@require_data
def filter_clusters(data):
    """Filter clusters by minimum trend score."""
    logger.info("GET /api/clusters/filter")
    
    # Get minScore parameter
    min_score_str = request.args.get('minScore')
    if not min_score_str:
        return error_response("Missing required parameter 'minScore'", 400)
    
    try:
        min_score = float(min_score_str)
    except ValueError:
        return error_response("Parameter 'minScore' must be a number", 400)
    
    if min_score < 0 or min_score > 100:
        return error_response("Parameter 'minScore' must be between 0 and 100", 400)
    
    clusters = extract_clusters(data)
    
    # Filter clusters
    filtered_clusters = [c for c in clusters if c['trendScore'] >= min_score]
    
    # Sort by trend score descending
    filtered_clusters.sort(key=lambda x: x['trendScore'], reverse=True)
    
    # Remove video details for summary view
    summary_clusters = []
    for cluster in filtered_clusters:
        summary = {k: v for k, v in cluster.items() if k != 'videos'}
        summary_clusters.append(summary)
    
    logger.info(f"Filtered {len(summary_clusters)} clusters with minScore >= {min_score}")
    return success_response(summary_clusters)


@app.route('/api/data/output.json', methods=['GET'])
def get_output_json():
    """Expose the raw output.json file."""
    logger.info("GET /api/data/output.json")
    
    if not os.path.exists(OUTPUT_FILE):
        return error_response(f"{OUTPUT_FILE} not found", 404)
    
    try:
        response = send_file(OUTPUT_FILE, mimetype='application/json', max_age=0)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        return response
    except Exception as e:
        logger.error(f"Error serving {OUTPUT_FILE}: {e}")
        return error_response(f"Error serving file: {str(e)}", 500)


@app.route('/api/data/trending_cluster.json', methods=['GET'])
def get_trending_cluster_json():
    """Return the current trending file, never a cached copy from an older repo."""
    logger.info("GET /api/data/trending_cluster.json")

    if os.path.exists(TRENDING_CLUSTER_FILE):
        try:
            with open(TRENDING_CLUSTER_FILE, "r", encoding="utf-8") as handle:
                trending_data = json.load(handle)
            logger.info("Serving local trending_cluster.json")
            return success_response(trending_data)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid local trending JSON: {e}")

    github_url = urljoin(GITHUB_RAW_BASE_URL, TRENDING_CLUSTER_FILE)
    try:
        logger.info(f"Fetching from: {github_url}")
        response = requests.get(
            github_url,
            timeout=GITHUB_REQUEST_TIMEOUT,
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache"},
            params={"t": int(datetime.now(timezone.utc).timestamp())},
        )
        
        if response.status_code == 404:
            return error_response(f"File not found on GitHub: {TRENDING_CLUSTER_FILE}", 404)
        
        if response.status_code == 403:
            logger.warning("GitHub rate limit may be exceeded")
            return error_response("GitHub API rate limit exceeded or access forbidden", 403)
        
        if response.status_code != 200:
            logger.error(f"GitHub returned status {response.status_code}")
            return error_response(f"Failed to fetch from GitHub. Status: {response.status_code}", 502)
        
        # Parse and validate the JSON
        try:
            trending_data = response.json()
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON from GitHub: {e}")
            return error_response("Invalid JSON format from GitHub", 500)
        
        # Return the data with success response format
        return success_response(trending_data)
        
    except requests.exceptions.Timeout:
        logger.error(f"Timeout fetching from GitHub: {github_url}")
        return error_response("Request timeout while fetching from GitHub", 504)
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching from GitHub: {e}")
        return error_response(f"Error fetching from GitHub: {str(e)}", 500)


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return error_response("Endpoint not found", 404)


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal error: {error}")
    return error_response("Internal server error", 500)


def main():
    """Run the Flask server."""
    port = int(os.environ.get('PORT', DEFAULT_PORT))
    host = os.environ.get('HOST', DEFAULT_HOST)
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'
    
    logger.info(f"Starting Cluster API server on {host}:{port}")
    logger.info(f"Debug mode: {debug}")
    
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    main()
