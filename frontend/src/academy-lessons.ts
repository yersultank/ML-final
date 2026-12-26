export type LessonGroup = 'Letters' | 'Words' | 'Phrases';

export interface Lesson {
  id: string;
  label: string;
  title: string;
  group: LessonGroup;
  cue: string;
  photo?: string;
  video?: { word: string; ref: string; credit: string };
}

export const ALPHABET_SOURCE = 'https://commons.wikimedia.org/wiki/File:ABC_pict.png';
export const LESSON_GROUPS: LessonGroup[] = ['Letters', 'Words', 'Phrases'];

const letterCues = [
  'Make a fist with your thumb alongside the index finger.',
  'Hold four fingers upright together and fold your thumb across your palm.',
  'Curve your fingers and thumb into an open C, with a visible gap.',
  'Point your index finger up. Use the other fingertips and thumb to form a rounded shape.',
  'Curl your fingers toward the thumb. Keep the thumb across the front of the hand.',
  'Touch your index finger and thumb in a circle, and extend the other three fingers.',
  'Extend your index finger and thumb to the side, roughly parallel. Curl the remaining fingers.',
  'Extend your index and middle fingers together to the side, with the other fingers folded.',
  'Make a fist and raise your little finger.',
  'Start with the I handshape. Trace a J with the tip of your little finger. Follow the arrow in the photo.',
  'Raise and separate the index and middle fingers. Put your thumb against the middle finger.',
  'Extend the index finger up and thumb sideways to make an L.',
  'Fold your fingers over the thumb, leaving the thumb tip beside the ring finger.',
  'Fold the index and middle fingers over the thumb. Compare the thumb placement with M.',
  'Bring your fingertips toward your thumb to make a rounded O.',
  'Make the K handshape and point it downward. Keep the thumb near the middle finger.',
  'Turn the G handshape so the index finger and thumb point down.',
  'Raise and cross the index and middle fingers. Keep the other fingers folded.',
  'Make a fist with the thumb across the front of the fingers.',
  'Tuck the thumb between the index and middle fingers so the tip shows.',
  'Hold your index and middle fingers upright and together.',
  'Hold your index and middle fingers upright and separate them into a V.',
  'Raise and separate the index, middle and ring fingers. Keep the little finger down.',
  'Curl the raised index finger into a hook. Fold the remaining fingers.',
  'Spread the thumb and little finger apart. Keep the other fingers folded.',
  'Point the index finger and trace a Z in front of you. Use the motion shown on the photo.',
];

const alphabet: Lesson[] = Array.from('ABCDEFGHIJKLMNOPQRSTUVWXYZ', (letter, index) => ({
  id: `letter-${letter.toLowerCase()}`, label: letter, title: letter, group: 'Letters',
  cue: letterCues[index], photo: `academy-media/alphabet/${letter.toLowerCase()}.webp`,
}));

const start = 'StartASL';
const school = 'Marie Katzenbach School for the Deaf';
type VideoRow = [label: string, title: string, word: string, ref: string, credit: string, cue: string];

// The video reference and credit come from each dictionary page's official Embed control.
const words: VideoRow[] = [
  ['HELLO', 'Hello', 'hello', 'x6jycjzxdt', start, 'Bring an open hand near your forehead and move it outward as shown.'],
  ['GOODBYE', 'Goodbye', 'goodbye', 'cu1ggxu1x1', 'Elemental ASL Concepts', 'Use the small wave in the example and watch how the fingers close.'],
  ['YES', 'Yes', 'yes', '0vzk33xp6j', start, 'Make a fist and nod it at the wrist.'],
  ['NO', 'No', 'no', '0vycdillx8', start, 'Bring your index and middle fingers down to meet your thumb.'],
  ['PLEASE', 'Please', 'please', 'nti5jzikz6', start, 'Move an open hand in a circle against the chest.'],
  ['SORRY', 'Sorry', 'sorry', 'thdxo8twup', start, 'Use a closed fist to make the small circular movement on your chest.'],
  ['HELP', 'Help', 'help', 'n0gkgpn8tf', start, 'Place the thumb-up hand on the other open palm and lift them together.'],
  ['AGAIN', 'Again', 'again', '8vaal0ngja', start, 'Curve the moving hand and bring its fingertips toward the open stationary palm.'],
  ['BABY', 'Baby', 'baby', 'ddnhl4pfst', start, 'Cradle your forearms and rock them gently together.'],
  ['BATHROOM', 'Bathroom', 'bathroom', '3j5zm95fvo', start, 'Make the T handshape and shake it side to side as shown.'],
  ['CAR', 'Car', 'car', 'v4xe34kkr1', start, 'Hold two fists in front of you and move them like a steering wheel.'],
  ['CAT', 'Cat', 'cat', '6o6gre9tkx', start, 'Watch the fingers pinch and draw outward near the cheek, like a whisker.'],
  ['EAT', 'Eat', 'eat', 'kpyrqtjqsr', start, 'Group the fingertips with the thumb and bring them to your mouth.'],
  ['FATHER', 'Father', 'father', 'wg99m7o6om', start, 'Spread your fingers and bring your thumb to your forehead.'],
  ['FINE', 'Fine', 'fine', 'eolhpuxryd', start, 'Use the spread-hand form from the video, bringing the thumb to your chest.'],
  ['FRIEND', 'Friend', 'friend', 'fbtp6tvfrc', start, 'Hook the two index fingers together, then reverse which finger is on top.'],
  ['GO_TO', 'Go to', 'go-to', 'srmqjmdm5w', 'Valencia ASL', 'Watch the direction and end point of the movement as the signer indicates going somewhere.'],
  ['HOUSE', 'House', 'house', 'ju7jdh6vne', start, 'Use both open hands to outline a roof and then the sides of the house.'],
  ['LEARN', 'Learn', 'learn', 'j8jxwh3fuf', start, 'Pick up from the open palm and bring the fingertips toward the forehead.'],
  ['LIKE', 'Like', 'like', 'r1poorqc7c', start, 'Follow how the thumb and middle finger come together as the hand moves away from the chest.'],
  ['LOVE', 'Love', 'love', 'tej0m2zew3', start, 'Cross your fists over your chest in a hugging movement.'],
  ['ME', 'Me', 'me', 'a8hynaqt1s', 'ASL Study', 'Point your index finger toward your own chest.'],
  ['MILK', 'Milk', 'milk', 'nw48mzcokb', start, 'Watch how the hand opens slightly and closes into a fist.'],
  ['MORE', 'More', 'more', 'qyegtcfc7a', start, 'Bring the grouped fingertips of both hands together.'],
  ['MOTHER', 'Mother', 'mother', 'xhumgambd0', start, 'Spread your fingers and bring your thumb to your chin.'],
  ['SAD', 'Sad', 'sad', 'idzih4ih1g', start, 'Follow the downward movement of the open hands in front of the face. Observe the facial expression too.'],
  ['SIGN', 'Sign', 'sign', '1yfx5nd6ot', start, 'Watch the two index fingers circle as the signer shows the verb “to sign.”'],
  ['TELEPHONE', 'Telephone', 'telephone', 'lqbptwto9d', start, 'Extend the thumb and little finger, then bring the hand beside your face like a handset.'],
  ['WANT', 'Want', 'want', '2ej1hwxoyp', start, 'Turn both palms upward and curve the fingers as you bring the hands toward you.'],
  ['WATER', 'Water', 'water', 'zx36azvpcf', start, 'Use the W handshape and tap the index-finger side against your chin.'],
  ['WHAT', 'What', 'what', 'semgzzsfnc', start, 'Watch the open, palm-up hands in the example and how the signer forms the question.'],
  ['WORK', 'Work', 'work', 's0u2jwt1oe', start, 'Make two fists. Watch where the moving wrist taps the stationary wrist.'],
];

const phrases: VideoRow[] = [
  ['THANK_YOU', 'Thank you', 'thank-you', 'pdmmfefdff', start, 'Start with the fingertips near your chin and move the hand outward toward the person you are thanking.'],
  ['ALL_DONE', 'All done', 'all-done', 'ptevdgfwrj', school, 'Watch how both open hands turn outward to indicate something is finished.'],
  ['HOW_ARE_YOU', 'How are you?', 'how-are-you', 'oxjauejrtb', start, 'Watch the order of the signs, the point toward the other person and the question expression.'],
  ['IM_FINE', 'I’m fine', 'im-fine', 'zeoyfra7iq', school, 'Follow the short sequence from the self-reference into FINE. Practice the full sequence in one window.'],
  ['MY_NAME_IS', 'My name is', 'my-name', 'mn73kaia1e', 'ASL Search', 'Practice MY NAME as shown. In a conversation it can be followed by a fingerspelled name. End after NAME for the camera check.'],
  ['NICE_TO_MEET_YOU', 'Nice to meet you', 'nice-to-meet-you', 'cw7hpmyhdd', start, 'Watch the transition from NICE to the meeting motion. Repeat the complete greeting as one sequence.'],
];

function videoLessons(group: LessonGroup, rows: VideoRow[]): Lesson[] {
  return rows.map(([label, title, word, ref, credit, cue]) => ({
    id: label.toLowerCase().replaceAll('_', '-'), label, title, group, cue, video: { word, ref, credit },
  }));
}

export const LESSONS = [...alphabet, ...videoLessons('Words', words), ...videoLessons('Phrases', phrases)];
