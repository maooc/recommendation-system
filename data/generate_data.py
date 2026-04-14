import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

n_users = 500
n_items = 200
n_interactions = 15000

user_ids = [f'U{1000 + i}' for i in range(n_users)]
item_ids = [f'I{100 + i}' for i in range(n_items)]

categories = ['Electronics', 'Books', 'Clothing', 'Home', 'Sports', 'Beauty', 'Food', 'Toys']
item_categories = {item: random.choice(categories) for item in item_ids}

item_prices = {item: round(random.uniform(10, 500), 2) for item in item_ids}

user_preferences = {}
for user in user_ids:
    preferred_categories = random.sample(categories, random.randint(2, 4))
    user_preferences[user] = {cat: random.uniform(0.5, 1.5) for cat in preferred_categories}

interactions = []
base_date = datetime(2024, 1, 1)

for _ in range(n_interactions):
    user = random.choice(user_ids)
    item = random.choice(item_ids)
    category = item_categories[item]
    
    base_rating = 3.0
    if category in user_preferences.get(user, {}):
        base_rating += user_preferences[user][category] * 1.5
    
    rating = min(5, max(1, base_rating + np.random.normal(0, 0.8)))
    rating = round(rating)
    
    interaction_date = base_date + timedelta(days=random.randint(0, 180))
    
    interactions.append({
        'user_id': user,
        'item_id': item,
        'rating': rating,
        'timestamp': interaction_date.strftime('%Y-%m-%d %H:%M:%S'),
        'category': category,
        'price': item_prices[item],
        'view_duration': random.randint(10, 600) if rating >= 3 else random.randint(5, 100),
        'is_purchase': rating >= 4 and random.random() > 0.3,
        'device': random.choice(['mobile', 'desktop', 'tablet'])
    })

df = pd.DataFrame(interactions)
df.to_csv('recommendation_data.csv', index=False)
print(f"Generated {len(interactions)} interaction records")
print(f"Users: {df['user_id'].nunique()}, Items: {df['item_id'].nunique()}")
print(df.head())
