n20emv2

- overall reliable, high quality data, very minor differences in onsets between the actual singing and the transcription spotted on handful of notes, Some legato notes split into small notes, interestingly maybe a little hard to detect, but overall, strong and reliable dataset.

- amateur singers

CSD english

- reliable, high quality data (professional singer)



CSD Korean 

- reliable, high quality data (professional singer)

- The reason why the transcription from the baseline model are better on the CSD Korean dataset is most likely because the Korean songs are overall slower, have more well-defined syllables from the language itself, with English having several consonants next to one another, nasals that may not be interpreted as a consonant and may be hard for the detector to hear. The singing is high quality in terms of pitch and other characteristics. The enunciation seems better in Korean than in English.



OPENCPOP

- high quality data (professional singer)

- glissando transcribed as several notes which can be confusing for the model 



ismir2014

- overall high quality data but one pitch error spotted on a small sample. Pitch could be imprecise because recordings are from amateur singers 

- hesitation in one transcription not transcribed although the note is there



TONAS

- high quality data overall but questionable transcription on vibrato, which happens to be prevalent in the dataset (long vibrato notes are cut into many small notes sometimes off, above or under the base pitch f0)
