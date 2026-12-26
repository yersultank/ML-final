export interface LocalReference {
  attribution: string;
  source: string;
  license: string;
  licenseUrl: string;
}

function signbank(id: number): LocalReference {
  return {
    attribution: 'ASL Signbank', source: `https://aslsignbank.com/dictionary/gloss/${id}.html`,
    license: 'CC BY-NC-SA 4.0', licenseUrl: 'https://creativecommons.org/licenses/by-nc-sa/4.0/',
  };
}

export const LOCAL_REFERENCES: Partial<Record<string, LocalReference>> = {
  hello: { attribution: 'E5SUON · Wikimedia Commons', source: 'https://commons.wikimedia.org/wiki/File:Hello1.ogv',
    license: 'CC BY-SA 3.0', licenseUrl: 'https://creativecommons.org/licenses/by-sa/3.0/' },
  again: signbank(400), 'all-done': signbank(456), baby: signbank(407), bathroom: signbank(32),
  car: signbank(428), cat: signbank(1037), eat: signbank(399), father: signbank(452), fine: signbank(455),
  friend: signbank(462), 'go-to': signbank(469), goodbye: signbank(425), help: signbank(483), house: signbank(486),
  learn: signbank(170), like: signbank(498), love: signbank(179), me: signbank(1711), milk: signbank(506),
  more: signbank(508), mother: signbank(509), no: signbank(512), please: signbank(527), sad: signbank(245),
  sign: signbank(256), sorry: signbank(566), telephone: signbank(546), 'thank-you': signbank(1198), want: signbank(1409),
  water: signbank(1414), what: signbank(1423), work: signbank(1450), yes: signbank(1472),
  'part-how': signbank(487), 'part-you': signbank(1712), 'part-name': signbank(511), 'part-my': signbank(2154),
  'part-meet': signbank(1620), 'part-nice': signbank(198),
};

export const PHRASE_PARTS: Partial<Record<string, { id: string; title: string }[]>> = {
  'how-are-you': [{ id: 'part-how', title: 'How' }, { id: 'part-you', title: 'Point toward the person' }],
  'im-fine': [{ id: 'me', title: 'I / me' }, { id: 'fine', title: 'Fine' }],
  'my-name-is': [{ id: 'part-my', title: 'My' }, { id: 'part-name', title: 'Name' }],
  'nice-to-meet-you': [{ id: 'part-nice', title: 'Nice' }, { id: 'part-meet', title: 'Meet' }],
};
