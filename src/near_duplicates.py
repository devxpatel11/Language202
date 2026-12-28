"""List test items whose nearest pool item has character 3-5-gram cosine >= 0.8. Writes results/near_duplicates.csv."""
from stats import *; from sklearn.feature_extraction.text import TfidfVectorizer; R = []
for c in CELLS:
    pool, test = pd.read_csv(DATA/f"splits/{c}.pool.csv.gz"), pd.read_csv(DATA/f"splits/{c}.test.csv"); v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), min_df=2, max_features=200000); D = v.fit_transform(pool.text); M = v.transform(test.text) @ D.T; mx = M.max(1).toarray().ravel(); j = np.asarray(M.argmax(1)).ravel()
    R += [(c, i, int(j[i]), round(float(mx[i]), 3), int(test.y[i] == pool.y[j[i]])) for i in np.where(mx >= .8)[0]]
pd.DataFrame(R, columns=["cell","test_row","nearest_pool_row","cosine","same_label"]).to_csv(RESULTS/"near_duplicates.csv", index=False)
