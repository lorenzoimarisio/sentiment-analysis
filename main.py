import langid
import pandas as pd
from iso639 import Lang # per convertire i nomi delle lingue in formato standard
import random
from tqdm import tqdm
import rich
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
# ctrl + Q per leggere la documentazione

df_langid = pd.read_csv('langid_dataset.csv') # carico il dataset in un dataframe
# print (df_langid) # lo stampo per vedere com'è fatto nella versione originale
# convert to language codes
df_langid['language'] = df_langid['language'].apply(lambda x: Lang(x).pt1) # per la colonna 'language' estrae un elemento x, lo converte in un oggetto lang e ne estrae il codice ISO
print (df_langid) # ho il dataset con il corretto formato iso delle lingue

#y_true = []
#y_pred = []

# esempio di come classificare tutto il dataset
#for index, row in tqdm(df_langid.iterrows(), total = len(df_langid)): # itero su ogni riga del dataframe + tqdm per avere la barra di progresso
#    sentence = row["Text"] # estraggo il testo da identificare
#    real_lang_code = row["language"] # estrae il codice iso corretto della lingua da identificare
#    y_true.append(real_lang_code) # aggiungo alla lista dei risultati veri
#    y_pred.append(langid.classify(sentence)[0]) # aggiungo alla lista il valore predetto (langid.classify() la funzione che lo identifica)

# print(df_langid.iloc[0, 1]) # iloc prende solo numeri
# print(df_langid.loc[1, "Text"]) # loc se voglio usare nome colonne
# esempio del risultato singolo
#
#iso = langid.classify(sentence1)
#print(iso)
random_values = random.randrange(0, len(df_langid))
print(random_values)
sentence_to_recognize = df_langid.loc[random_values, "Text"]
answer = df_langid.loc[random_values, "language"]
check = df_langid.iloc[random_values]
print("Check variabili \n")
# print(sentence_to_recognize)
print(answer)
# print(check)

ai_answer = langid.classify(sentence_to_recognize)
print("Risposta AI")
print(ai_answer[0])


def sentiment_scores(sentence):
    sid_obj = SentimentIntensityAnalyzer()
    sentiment_dict = sid_obj.polarity_scores(sentence)

    print(f"Sentiment Scores: {sentiment_dict}")
    print(f"Sentiment negative: {sentiment_dict['neg']*100}%")
    print(f"Sentiment neutral: {sentiment_dict['neu'] * 100}%")
    print(f"Sentiment positive: {sentiment_dict['pos'] * 100}%")

    if sentiment_dict['compound'] >= 0.05:
        print("positive overall")
    elif sentiment_dict['compound'] <= -0.05:
        print("negative overall")
    else:
        print("neutral overall")

df_en = df_langid[df_langid['language'] == 'en']
rand_row = df_en.sample(n=1)
sentence = rand_row['Text'].iloc[0]
print(f"this is the sentence:{sentence}")

sentiment_scores(sentence)
