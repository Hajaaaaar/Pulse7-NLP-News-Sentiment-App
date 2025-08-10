
# Import some libraries

import requests
import json
import nltk
import re
import pandas as pd
import streamlit as st
from collections import defaultdict, Counter
from transformers import pipeline
import plotly.express as px
from datetime import datetime
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from nltk.corpus import stopwords


from nltk.sentiment.vader import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')


# API endpoint from the newly deployed service

API_URL = "https://zfgp45ih7i.execute-api.eu-west-1.amazonaws.com/sandbox/api/search"
API_KEY = "STU38746G38B7RB46GBER"

headers = {
    "Content-Type": "application/json",
    "x-api-key": API_KEY
}

stop_words = set(stopwords.words('english'))

# logo 

st.image("logo.png", use_container_width=True)

# User Input Field
query_text = st.text_input("Enter a search query:")
# Button to trigger API call
if st.button("Analyze"):
    # Prepare API payload

    # Edit the below to get different data
    payload = {
    "query_text": query_text,
    "result_size": 100,
    }

    response = requests.post(API_URL, headers=headers, data=json.dumps(payload))
    json_response = response.json()
    grouped_results = defaultdict(list)
    grouped_results2 = defaultdict(list)

    for item in json_response['results']:
        if not item["timestamp"]:
            continue
        else:
            date = item["timestamp"].split("T")[0]
            grouped_results[date].append(item["summary"])
            grouped_results2[date].append(item)
    
    grouped_results = dict(grouped_results)
    grouped_results2 = dict(grouped_results2)

    #sorted_group_counts = {date: len(grouped_results[date]) for date in sorted(grouped_results)}
    #print(json.dumps(grouped_results, indent=4))

 

    
    df = pd.json_normalize(json_response['results'])
    daily_dfs = {}
    for date, articles in grouped_results2.items():
        daily_dfs[date] = pd.json_normalize(articles)



    ## Clean data
    def clean_text(text):
        """
        - Convert to lowercase
        - Remove URLs
        - Remove punctuation / non-alpha
        - Collapse multiple spaces
        """
        if not isinstance(text, str):
            return ""
        # Remove URLs (very basic)
        text = re.sub(r"http\S+|www\.\S+", "", text)
        # Lowercase
        text = text.lower()
        # Keep only letters and spaces
        text = re.sub(r"[^a-z\s]", " ", text)
        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df['clean_summary'] = df['summary'].apply(clean_text)
    for daily_df in daily_dfs.values():
        daily_df['clean_summary'] = daily_df['summary'].apply(clean_text)


    ## Sentiment analysis example
    sia = SentimentIntensityAnalyzer()

    def get_sentiment_scores(text):
        """
        Returns a dict with these keys:
        - neg: negative sentiment score
        - neu: neutral score
        - pos: positive score
        - compound: normalized, weighted composite (-1 to +1)
        """
        return sia.polarity_scores(text)
    
    def remove_stopword(text, q):
        if not isinstance(text, str):
            return ""
        custom_stopwords = stop_words.copy()  
        custom_stopwords.update(q.lower().split())  
        words = text.lower().split()
        filtered = [word for word in words if word not in custom_stopwords]
        return " ".join(filtered)


    df['clean_summary'] = df['summary'].apply(clean_text)
    df['published_date'] = pd.to_datetime(df['timestamp'], errors='coerce').dt.date
    df['sentiment'] = df['clean_summary'].apply(get_sentiment_scores)
    df['sent_compound'] = df['sentiment'].apply(lambda d: d['compound'])
    df['clean_text'] = df['clean_summary'].apply(lambda x: remove_stopword(x, query_text))



    daily_best = df.groupby('published_date').apply(lambda g: g.loc[g['sent_compound'].idxmax()]).reset_index(drop=True)
    daily_worst = df.groupby('published_date').apply(lambda g: g.loc[g['sent_compound'].idxmin()]).reset_index(drop=True)

    # Apply to each summary
    for daily_df in daily_dfs.values():
        daily_df['sentiment'] = daily_df['clean_summary'].apply(get_sentiment_scores)

    # Split into separate columns if you like
    for daily_df in daily_dfs.values():
        daily_df['sent_neg'] = daily_df['sentiment'].apply(lambda d: d['neg'])
        daily_df['sent_neu'] = daily_df['sentiment'].apply(lambda d: d['neu'])
        daily_df['sent_pos'] = daily_df['sentiment'].apply(lambda d: d['pos'])
        daily_df['sent_compound'] = daily_df['sentiment'].apply(lambda d: d['compound'])
    

    # Quick look at top 5 compound scores
    #print(df1[['clean_summary', 'sent_compound', 'timestamp']].sort_values(by='sent_compound', ascending=False).head())
    #print(df1[['clean_summary', 'sent_compound', 'timestamp']].sort_values(by='sent_compound').head())

    def todate(ts):
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S").strftime("%Y-%m-%d")

    dfs = list(daily_dfs.values())
    sorted_dates = sorted(daily_dfs.keys())
    dfs = [daily_dfs[date] for date in sorted_dates]




    x_data = sorted_dates
    y_data = [df['sent_compound'].tolist() for df in dfs]
    colors = ['rgba(93, 164, 214, 0.5)', 'rgba(255, 144, 14, 0.5)', 'rgba(44, 160, 101, 0.5)',
            'rgba(255, 65, 54, 0.5)', 'rgba(207, 114, 255, 0.5)', 'rgba(127, 96, 0, 0.5)', 'rgba(255, 99, 71, 0.5)']
    # Create figure
    fig = go.Figure()

    # Add traces for each day
    for xd, yd, cls in zip(x_data, y_data, colors):
        fig.add_trace(go.Box(
            y=yd,
            name=xd,
            boxpoints='all',  # Show all points
            jitter=0.5,  # Spread points
            whiskerwidth=0.2,
            fillcolor=cls,
            marker_size=2,
            line_width=1
        ))

    # Update layout
    fig.update_layout(
        title=dict(text=query_text),
        yaxis=dict(
            autorange=True,
            showgrid=True,
            zeroline=True,
            zerolinecolor='green',
            zerolinewidth=3,  # Increase thickness for better visibility
            dtick=0.2,  # Adjust tick spacing for sentiment scores
            gridcolor='rgb(255, 255, 255)',
            gridwidth=1,
        ),
        margin=dict(l=40, r=30, b=80, t=100),
        paper_bgcolor='rgb(243, 243, 243)',
        plot_bgcolor='rgb(243, 243, 243)',
        showlegend=False
    )

    # Show plot
    st.plotly_chart(fig)




    # Sentiment over time

    #Word Cloud
    # Basic word frequency from summaries
    words = " ".join(df['clean_text']).split()
    word_freq = dict(Counter(words).most_common(50))

    # Word cloud (requires matplotlib backend)
    wc = WordCloud(width=800, height=300, background_color='white').generate_from_frequencies(word_freq)
    st.subheader("🧠 Top Words in Summaries")
    st.image(wc.to_image())
    

    #pipe = pipeline("summarization", model="facebook/bart-large-cnn", max_length=30)
    #faster summariser
    pipe = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", max_length=30, do_sample=True)

    # daily_summaries = []

    query_results = json.dumps(grouped_results, indent=4)
    # print(grouped_results)

    for day in grouped_results:
        to_summarize = ""
        summaries = grouped_results[day] #['summary1', 'summary2'...]
        for summary in summaries:
            to_summarize += summary
        # print(to_summarize)

    sorted_by_day = sorted(grouped_results.keys())

    #summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

    for day in sorted_by_day:
        summaries = grouped_results[day]
        st.write(day)
        to_summarize = " ".join(summaries)[:2024]  # Limit input size
        summary = pipe(to_summarize, max_length=100, num_beams=2, do_sample=False)
        st.write(summary[0]["summary_text"])




    # Find index of the most positive (max compound) and most negative (min compound) summaries
    st.write("\n📅 Best & Worst News Articles Each Day:\n")

    for date in sorted(df['published_date'].dropna().unique()):
        st.write(f"\n📅 Date: {date}")
        
        best = daily_best[daily_best['published_date'] == date].iloc[0]
        st.write(f"\n✅ Most Positive Article:")
        st.write(f"🔹 Title: {best['title']}")
        st.write(f"📝 Summary: {best['summary'][:300]}{'...' if len(best['summary']) > 300 else ''}")
        st.write(f"🙂 Sentiment Score: {round(best['sent_compound'], 3)}")
        st.write(f"🔗 URL: {best['url']}")

        worst = daily_worst[daily_worst['published_date'] == date].iloc[0]
        st.write(f"\n❌ Most Negative Article:")
        st.write(f"🔹 Title: {worst['title']}")
        st.write(f"📝 Summary: {worst['summary'][:300]}{'...' if len(worst['summary']) > 300 else ''}")
        st.write(f"🙁 Sentiment Score: {round(worst['sent_compound'], 3)}")
        st.write(f"🔗 URL: {worst['url']}")
        
        st.write("\n" + "=" * 80 + "\n")

    
    
