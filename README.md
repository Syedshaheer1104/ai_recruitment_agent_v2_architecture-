# ai_recruitment_agent_v2_architecture-
AI-DRIVEN RECOMMENDATION FRAMEWORK:  LEVERAGING NLP AND RETRIEVAL-AUGMENTED GENERATION
# ==============================================================================
# AI-DRIVEN RECRUITMENT AGENT FRAMEWORK (ARCHITECTURE V2)
# An Agentic Project leveraging NLP, Two-Stage RAG, and Structured GenAI.
#
# V2 Advanced Features Implemented:
# 1. Contextual Skill Extraction & Certification Tiers.
# 2. Meta-Agent Thresholding (Hard Boundaries).
# 3. Two-Stage Semantic Engine (Bi-Encoder Retrieval -> Cross-Encoder Re-rank).
# 4. Multiplicative Continuous Compliance & Additive Certification Bonuses.
# 
# Dependencies:
# pip install pydantic sentence-transformers numpy scikit-learn requests
# ==============================================================================

import os
import json
import time
import numpy as np
import requests
from typing import List, Dict, Any, Type, Tuple
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, CrossEncoder

# ==============================================================================
# 1. ADVANCED DATA SCHEMAS (Architecture V2)
# ==============================================================================

class Skill(BaseModel):
    """Contextual Skill Object."""
    name: str
    proficiency_inferred: str = Field(description="e.g., Beginner, Intermediate, Expert")
    context: str = Field(description="How the skill was applied in their experience.")

class Certification(BaseModel):
    """Weighted Certification Object."""
    name: str
    issuer: str
    relevance_to_jd: float = Field(description="0.0 to 1.0 relevance to current job.")
    issuer_tier: str = Field(description="'Tier 1', 'Tier 2', or 'Tier 3'")

class Experience(BaseModel):
    title: str
    company: str
    years_of_experience: float
    description: str

class CandidateProfile(BaseModel):
    full_name: str
    summary: str
    total_experience_years: float
    skills: List[Skill]  # Upgraded from List[str]
    certifications: List[Certification] # New V2 Feature
    projects: List[str]
    education: str
    experience: List[Experience]

class JobDescriptionProfile(BaseModel):
    title: str
    required_skills: List[str]
    preferred_skills: List[str]
    min_experience_years: float
    responsibilities_summary: str

class ScoringWeights(BaseModel):
    """Dynamic scoring weights & thresholds extracted by the Meta-Agent."""
    semantic: float = Field(description="Weight for overall semantic fit (0.0 to 1.0).")
    keyword: float = Field(description="Weight for specific keyword overlap (0.0 to 1.0).")
    min_semantic_threshold: float = Field(description="Hard veto boundary for semantic match.")
    min_overall_threshold: float = Field(description="Hard veto boundary for final combined score.")
    justification: str

class Rationale(BaseModel):
    match_summary: str
    strengths: List[str]
    gaps: List[str]
    recommendation: str

# ==============================================================================
# MOCK DATA (Simulating V2 Complex Extraction)
# ==============================================================================
MOCK_JD_TEXT = "Senior AI/ML Engineer (RAG Systems). 5+ years experience required."

# ==============================================================================
# 2. LOCAL VECTOR STORE SIMULATION
# ==============================================================================

class LocalVectorStore:
    def __init__(self):
        self.storage: Dict[str, Tuple[List[float], Dict[str, Any], str]] = {}

    def upsert(self, doc_id: str, vector: List[float], payload: Dict[str, Any], raw_text: str):
        self.storage[doc_id] = (vector, payload, raw_text)

    def query(self, query_vector: List[float], top_k: int = 5) -> List[Tuple[str, float, Dict[str, Any], str]]:
        if not self.storage:
            return []
            
        results = []
        q_vec = np.array(query_vector).reshape(1, -1)
        for doc_id, (vector, payload, raw_text) in self.storage.items():
            doc_vec = np.array(vector).reshape(1, -1)
            similarity = float(cosine_similarity(q_vec, doc_vec)[0][0])
            results.append((doc_id, similarity, payload, raw_text))
            
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

# ==============================================================================
# 3. CORE RECRUITMENT AGENT (V2)
# ==============================================================================

class RecruitmentAgent:
    def __init__(self):
        print("Initializing Two-Stage Semantic Engine (This may take a moment to load models)...")
        # Stage 1 Retrieval Model (Bi-Encoder)
        self.bi_encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Stage 2 Re-ranking Model (Cross-Encoder)
        # Using a fast, highly accurate MS-MARCO model for deep contextual overlap
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        self.vector_store = LocalVectorStore()

    def _mock_parse_candidate(self, cid: str) -> CandidateProfile:
        """Simulates the V2 parsing extraction of contextual skills and certifications."""
        if cid == "C001":
            return CandidateProfile(
                full_name="Alice Johnson",
                summary="Highly motivated Software Engineer with 5 years experience in AI/ML.",
                total_experience_years=5.0,
                skills=[
                    Skill(name="Python", proficiency_inferred="Expert", context="Architected scalable backend processing 10TB/day."),
                    Skill(name="TensorFlow", proficiency_inferred="Intermediate", context="Built recommendation engines.")
                ],
                certifications=[
                    Certification(name="AWS Certified Machine Learning - Specialty", issuer="Amazon Web Services", relevance_to_jd=0.90, issuer_tier="Tier 1")
                ],
                projects=["Real-time recommendation engine"],
                education="MS Computer Science",
                experience=[Experience(title="Senior Engineer", company="TechCorp", years_of_experience=5.0, description="Led ML team.")]
            )
        else:
            return CandidateProfile(
                full_name="Bob Smith",
                summary="Junior developer specializing in web apps.",
                total_experience_years=1.0,
                skills=[Skill(name="Python", proficiency_inferred="Beginner", context="Used in college scripting projects.")],
                certifications=[
                    Certification(name="Intro to Coding", issuer="Local Udemy Clone", relevance_to_jd=0.20, issuer_tier="Tier 3")
                ],
                projects=["Dashboard UI"],
                education="BS Web Design",
                experience=[Experience(title="Intern", company="WebDev Co", years_of_experience=1.0, description="UI work.")]
            )

    def _mock_parse_jd(self) -> JobDescriptionProfile:
        return JobDescriptionProfile(
            title="Senior AI/ML Engineer (RAG Systems)",
            required_skills=['Python', 'TensorFlow', 'Vector Databases'],
            preferred_skills=['AWS'],
            min_experience_years=5.0,
            responsibilities_summary="Design and implement ML pipelines and RAG architectures."
        )

    def determine_scoring_weights(self, jd_profile: JobDescriptionProfile) -> ScoringWeights:
        """Meta-Agent dictates thresholds based on role seniority."""
        print("\n[Meta-Agent] Analyzing JD to set thresholds and weights...")
        return ScoringWeights(
            semantic=0.60,
            keyword=0.40,
            min_semantic_threshold=0.30, # Hard veto limit
            min_overall_threshold=0.60,  # Hard veto limit
            justification="Senior role requires strict compliance boundaries and high cross-encoder semantic thresholds."
        )

    def index_candidates(self, candidates: Dict[str, CandidateProfile]):
        print("\n[Stage 1] Indexing candidate profiles into Vector Store...")
        for cid, profile in candidates.items():
            skill_text = ", ".join([f"{s.name} ({s.proficiency_inferred})" for s in profile.skills])
            cert_text = ", ".join([c.name for c in profile.certifications])
            raw_text = f"Summary: {profile.summary}. Skills: {skill_text}. Certs: {cert_text}."
            
            vector = self.bi_encoder.encode(raw_text).tolist()
            self.vector_store.upsert(cid, vector, profile.model_dump(), raw_text)

    def calculate_cert_bonus(self, certifications: List[Dict[str, Any]]) -> float:
        """Architecture V2: Weighted Certification Bonus Calculation."""
        tier_multipliers = {"Tier 1": 1.0, "Tier 2": 0.5, "Tier 3": 0.1}
        bonus = 0.0
        for cert in certifications:
            mult = tier_multipliers.get(cert.get('issuer_tier', 'Tier 3'), 0.1)
            relevance = cert.get('relevance_to_jd', 0.0)
            bonus += (relevance * mult) * 0.05 # 5% max theoretical boost per cert
            
        return min(0.10, bonus) # Hard cap at 10% total bonus

    def match_and_rank(self, jd_profile: JobDescriptionProfile, weights: ScoringWeights) -> List[Dict[str, Any]]:
        print("\n[Stage 2] Executing Multi-Stage Reasoning & V2 Continuous Mathematics...")
        
        # Format JD query
        jd_text = f"{jd_profile.title}. {jd_profile.responsibilities_summary}"
        jd_vector = self.bi_encoder.encode(jd_text).tolist()
        jd_required = set([s.lower() for s in jd_profile.required_skills])
        
        # STAGE 1: Fast Retrieval via Bi-Encoder
        retrieved_docs = self.vector_store.query(jd_vector, top_k=10)
        
        ranking = []
        for cid, bi_sim, profile_dict, cand_text in retrieved_docs:
            
            # STAGE 2: Deep Semantic Re-ranking via Cross-Encoder
            # Cross encoders evaluate the relationship dynamically
            cx_score_logit = self.cross_encoder.predict([jd_text, cand_text])
            # Apply sigmoid to normalize logit to 0.0 -> 1.0 probability range
            s_cx = float(1 / (1 + np.exp(-cx_score_logit)))
            
            # HARD VETO 1: Semantic Threshold
            if s_cx < weights.min_semantic_threshold:
                print(f"  -> {profile_dict['full_name']} failed Semantic Gate (Score: {s_cx:.2f} < {weights.min_semantic_threshold})")
                continue
            
            # V2 KEYWORD SCORE: Contextual overlapping
            cand_skills = [s['name'].lower() for s in profile_dict['skills']]
            intersection = len(jd_required.intersection(set(cand_skills)))
            s_ctx_key = intersection / len(jd_required) if len(jd_required) > 0 else 0
            
            # V2 CONTINUOUS COMPLIANCE (Multiplier)
            cand_years = profile_dict['total_experience_years']
            req_years = jd_profile.min_experience_years
            s_comp = min(1.0, cand_years / req_years) if req_years > 0 else 1.0
            
            # V2 CERTIFICATION BONUS (Additive)
            s_cert = self.calculate_cert_bonus(profile_dict['certifications'])
            
            # V2 FINAL MATHEMATICAL FORMULA
            base_score = (weights.semantic * s_cx) + (weights.keyword * s_ctx_key)
            final_score = min(1.0, (base_score * s_comp) + s_cert)
            
            # HARD VETO 2: Overall Threshold
            if final_score < weights.min_overall_threshold:
                 print(f"  -> {profile_dict['full_name']} failed Overall Gate (Score: {final_score:.2f} < {weights.min_overall_threshold})")
                 continue
                 
            ranking.append({
                'candidate_id': cid,
                'candidate_name': profile_dict['full_name'],
                'relevance_percentage': round(final_score * 100, 2),
                'scores_breakdown': {
                    'cross_encoder_semantic': round(s_cx, 4),
                    'keyword_match': round(s_ctx_key, 4),
                    'compliance_multiplier': round(s_comp, 4),
                    'certification_bonus': round(s_cert, 4),
                    'base_score': round(base_score, 4)
                }
            })
            
        ranking.sort(key=lambda x: x['relevance_percentage'], reverse=True)
        return ranking

# ==============================================================================
# PIPELINE EXECUTION
# ==============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("STARTING ARCHITECTURE V2 RECRUITMENT PIPELINE")
    print("=" * 80)

    agent = RecruitmentAgent()
    
    # 1. Parse Data (Simulating V2 Contextual extractions)
    jd_profile = agent._mock_parse_jd()
    candidates = {
        "C001": agent._mock_parse_candidate("C001"), # Alice
        "C002": agent._mock_parse_candidate("C002")  # Bob
    }
    
    # 2. Meta-Agent Threshold Planning
    weights = agent.determine_scoring_weights(jd_profile)
    
    # 3. Two-Stage Index & Retrieve
    agent.index_candidates(candidates)
    
    # 4. Math execution (Veto, Compliance Multipliers, Cert Bonuses)
    final_ranking = agent.match_and_rank(jd_profile, weights)
    
    print("\n" + "="*80)
    print("=== FINAL V2 RANKING REPORT ===")
    print("="*80)
    
    if not final_ranking:
         print("All candidates were vetoed by the Meta-Agent thresholds.")
         
    for item in final_ranking:
        print(f"\nRANK: {final_ranking.index(item) + 1} | Candidate: {item['candidate_name']} ({item['candidate_id']})")
        print(f"  FINAL RELEVANCE SCORE: {item['relevance_percentage']}%")
        print("  --- Mathematics Breakdown ---")
        brk = item['scores_breakdown']
        print(f"  Cross-Encoder Semantic: {brk['cross_encoder_semantic']} (Weight: {weights.semantic})")
        print(f"  Keyword Overlap:        {brk['keyword_match']} (Weight: {weights.keyword})")
        print(f"  -> Base Score =         {brk['base_score']}")
        print(f"  Compliance Penalty:     x {brk['compliance_multiplier']} (Multiplier)")
        print(f"  Certifications Boost:   + {brk['certification_bonus']} (Additive Bonus)")
        print("-" * 80)
