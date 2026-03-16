import streamlit as st
import streamlit as st

st.markdown("""
<style>

h1 {
color:#2E86C1;
text-align:center;
}

.skill-box{
padding:8px;
margin:5px;
border-radius:8px;
display:inline-block;
font-weight:bold;
}

.detected{
background-color:#D4EFDF;
color:#1E8449;
}

.required{
background-color:#D6EAF8;
color:#1B4F72;
}

.missing{
background-color:#FADBD8;
color:#C0392B;
}

</style>
""", unsafe_allow_html=True)
import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.markdown("<h1>🤖 AI Resume Screening System</h1>", unsafe_allow_html=True)

# Skill database
skills_db = [
"python","java","sql","machine learning","deep learning",
"tensorflow","pytorch","pandas","numpy","data analysis",
"power bi","tableau","excel","aws","docker","kubernetes",
"html","css","javascript","react","nodejs"
]

# Job description input
job_description = st.text_area("Paste Job Description")

# Upload resume
uploaded_file = st.file_uploader("Upload Resume", type=["pdf"])

def extract_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


def extract_skills(text):
    found_skills = []
    for skill in skills_db:
        if skill.lower() in text.lower():
            found_skills.append(skill)
    return found_skills


def extract_projects(text):
    projects = []
    pattern = r'projects?(.*?)(experience|education|skills|$)'
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)

    if match:
        projects_text = match.group(1)
        projects = projects_text.split("\n")

    return projects


if uploaded_file and job_description:

    resume_text = extract_text(uploaded_file)

    documents = [job_description, resume_text]

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(vectors[0:1], vectors[1:]).flatten()[0]

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    missing_skills = [skill for skill in job_skills if skill not in resume_skills]

    projects = extract_projects(resume_text)

    st.subheader("Resume Score")
    st.write(round(similarity,2))

    st.subheader("Detected Skills")
    st.write(resume_skills)

    st.subheader("Required Skills")
    st.write(job_skills)

    st.subheader("Missing Skills")
    st.write(missing_skills)

    st.subheader("Projects Found")
    st.write(projects)