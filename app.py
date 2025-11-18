# app.py - Complete Job Recommendation System
import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Job Recommendation System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .job-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 1rem;
        border-left: 5px solid #1f77b4;
    }
    .match-score {
        font-size: 1.2rem;
        font-weight: bold;
        color: #ff4b4b;
    }
    .company-name {
        font-size: 1.3rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and preprocess the job data"""
    try:
        df = pd.read_csv("job_descriptions.csv")
        df.dropna(inplace=True)
        st.success(f"✅ Loaded {len(df)} job listings")
        return df
    except FileNotFoundError:
        st.error("❌ job_descriptions.csv file not found! Please make sure the file is in the same directory.")
        return None

@st.cache_resource
def setup_tfidf(df):
    """Setup TF-IDF vectorizer"""
    selected_features = ['Job Id','Marks', 'Experience', 'Qualifications', 'Preference','Role' ,'Work Type']
    available_features = [feature for feature in selected_features if feature in df.columns]
    
    def preprocess_text_enhanced(row):
        features_text = []
        for feature in available_features:
            if pd.notna(row[feature]):
                text = str(row[feature]).lower()
                text = re.sub(r'[^a-zA-Z\s]', '', text)
                if feature == 'Experience':
                    text = "experience " + text + " experience"
                elif feature == 'Qualifications':
                    text = "qualification " + text + " qualification"
                features_text.append(text)
        return ' '.join(features_text)
    
    df['Enhanced_Features'] = df.apply(preprocess_text_enhanced, axis=1)
    
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    
    X_tfidf = tfidf.fit_transform(df['Enhanced_Features'])
    return tfidf, X_tfidf, df

def calculate_skills_match(user_skills, job_skills):
    """Calculate how well user skills match job requirements"""
    if not user_skills:
        return 0
    
    job_skills_lower = str(job_skills).lower()
    matches = 0
    
    for skill in user_skills:
        skill_clean = skill.strip().lower()
        if skill_clean and skill_clean in job_skills_lower:
            matches += 1
    
    return matches / len(user_skills) if user_skills else 0

def calculate_marks_match(user_marks, job_marks):
    """Calculate marks compatibility"""
    try:
        user_marks = float(user_marks)
        job_marks = float(job_marks)
        
        if user_marks >= job_marks:
            return 1.0
        else:
            return max(0.3, user_marks / job_marks)
    except:
        return 0.5

def calculate_salary_match(user_salary, job_salary):
    """Calculate salary compatibility"""
    try:
        user_nums = re.findall(r'\d+', user_salary.replace('K', '000'))
        job_nums = re.findall(r'\d+', job_salary.replace('K', '000'))
        
        if user_nums and job_nums:
            user_min = int(user_nums[0])
            job_min = int(job_nums[0])
            
            if job_min >= user_min:
                return 1.0
            else:
                return max(0.3, job_min / user_min)
    except:
        pass
    return 0.5

def recommend_jobs(user_profile, df, tfidf, X_tfidf, top_n=10):
    """Generate job recommendations based on user inputs"""
    
    # Calculate similarity
    user_text = f"{' '.join(user_profile['skills'])} {user_profile['experience']} {user_profile['education']}"
    user_vector = tfidf.transform([user_text])
    similarity_scores = cosine_similarity(user_vector, X_tfidf)[0]
    
    # Create results dataframe
    results = df.copy()
    results['Similarity_Score'] = similarity_scores
    
    # Calculate matching scores
    results['Skills_Match'] = results['skills'].apply(
        lambda x: calculate_skills_match(user_profile['skills'], str(x))
    )
    
    results['Marks_Match'] = results['Marks'].apply(
        lambda x: calculate_marks_match(user_profile['marks'], x)
    )
    
    results['Salary_Match'] = results['Salary Range'].apply(
        lambda x: calculate_salary_match(user_profile['salary_range'], str(x))
    )
    
    # Calculate final weighted score
    results['Final_Score'] = (
        results['Similarity_Score'] * 0.40 +
        results['Skills_Match'] * 0.30 +
        results['Marks_Match'] * 0.20 +
        results['Salary_Match'] * 0.10
    )
    
    return results.nlargest(top_n, 'Final_Score')

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎯 Job Recommendation System</h1>', unsafe_allow_html=True)
    
    # Load data
    with st.spinner('Loading job data...'):
        df = load_data()
    
    if df is None:
        return
    
    # Setup TF-IDF
    with st.spinner('Setting up recommendation engine...'):
        tfidf, X_tfidf, df_processed = setup_tfidf(df)
    
    # Sidebar for user input
    st.sidebar.header("🔍 Your Profile")
    
    with st.sidebar.form("user_profile_form"):
        st.subheader("Tell us about yourself")
        
        skills = st.text_input("Skills (comma-separated)", placeholder="python, sql, machine learning, data analysis")
        experience = st.selectbox("Experience", ["0-1 years", "1-3 years", "3-5 years", "5-8 years", "8+ years"])
        marks = st.slider("Degree Marks (0-100)", 0, 100, 75)
        education = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD"])
        salary_range = st.selectbox("Desired Salary Range", ["$30K-$50K", "$50K-$70K", "$70K-$90K", "$90K-$120K", "$120K+"])
        
        submitted = st.form_submit_button("🎯 Get Job Recommendations")
    
    # Main content area
    if submitted:
        if not skills.strip():
            st.warning("⚠️ Please enter your skills to get recommendations.")
            return
        
        # Create user profile
        user_profile = {
            'skills': [skill.strip().lower() for skill in skills.split(',')],
            'experience': experience,
            'marks': str(marks),
            'education': education,
            'salary_range': salary_range
        }
        
        # Get recommendations
        with st.spinner('Finding the best jobs for you...'):
            recommendations = recommend_jobs(user_profile, df_processed, tfidf, X_tfidf, top_n=8)
        
        # Display results
        st.success(f"🎉 Found {len(recommendations)} job recommendations for you!")
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Jobs", len(recommendations))
        with col2:
            avg_match = recommendations['Final_Score'].mean()
            st.metric("Average Match", f"{avg_match:.1%}")
        with col3:
            avg_salary = recommendations['Marks'].mean()
            st.metric("Average Job Score", f"{avg_salary:.1f}/100")
        with col4:
            top_match = recommendations['Final_Score'].max()
            st.metric("Best Match", f"{top_match:.1%}")
        
        st.markdown("---")
        
        # Display job cards
        st.subheader("💼 Your Top Job Recommendations")
        
        for i, (idx, job) in enumerate(recommendations.iterrows(), 1):
            with st.container():
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f'<div class="job-card">', unsafe_allow_html=True)
                    st.markdown(f'<div class="company-name">{job["Job Title"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'**Company:** {job["Company"]} | **Role:** {job["Role"]}')
                    st.markdown(f'**Location:** {job["Country"]} | **Work Type:** {job["Work Type"]}')
                    st.markdown(f'**Salary:** {job["Salary Range"]} | **Job Score:** {job["Marks"]}/100')
                    st.markdown(f'**Requirements:** {job["Qualifications"]} | {job["Experience"]}')
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    match_score = job['Final_Score']
                    st.markdown(f'<div class="match-score">{match_score:.1%}</div>', unsafe_allow_html=True)
                    st.progress(float(match_score))
                    st.caption("Match Score")
            
            st.markdown("---")
        
        # Download button for results
        csv = recommendations[['Job Title', 'Company', 'Country', 'Work Type', 'Salary Range', 'Marks', 'Final_Score']].to_csv(index=False)
        st.download_button(
            label="📥 Download Recommendations",
            data=csv,
            file_name="job_recommendations.csv",
            mime="text/csv"
        )
    
    else:
        # Welcome message when no search has been performed
        st.markdown("""
        ### 👋 Welcome to Your Career Assistant!
        
        Ready to find your dream job? Here's how it works:
        
        1. **Fill out your profile** in the sidebar ←
        2. **Enter your skills** (comma-separated)
        3. **Select your experience level**
        4. **Choose your education**
        5. **Set your salary expectations**
        6. **Click 'Get Job Recommendations'**
        
        Our AI will analyze thousands of jobs to find the perfect matches for you!
        
        ---
        
        **💡 Tips for better results:**
        - Be specific with your skills
        - Include all relevant technologies
        - Be realistic with salary expectations
        - Consider your actual experience level
        """)
        
        # Show some statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Jobs Available", len(df))
        with col2:
            st.metric("Average Job Score", f"{df['Marks'].mean():.1f}/100")
        with col3:
            st.metric("Top Companies", df['Company'].nunique())

    # Team Section
    st.markdown("---")
    st.subheader("👥 Meet Our Team")

    team_members = [
        {"name": "Sujan Bhattarai", "role": "Backend Developer", "image": "./sujan.jpg"},
        {"name": "Sherab Loday", "role": "ML Engineer", "image": "./sherab.jpg"},
        {"name": "Kabita Ghimiray", "role": "Frontend Developer", "image": "./kabita.jpg"},
    ]

    cols = st.columns(len(team_members))

    for col, member in zip(cols, team_members):
        with col:
            st.image(member["image"], width=150)  # Adjust width
            st.markdown(f"**{member['name']}**")
            st.markdown(f"*{member['role']}*")


if __name__ == "__main__":
    main()