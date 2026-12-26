const requests = new Map<string, Promise<unknown>>();

export function detectorFile(folder: string, file: string): string {
  return new URL(`detector/${folder}/${file}`, document.baseURI).href;
}

export function detectorConstructor<T>(folder: string, name: string): Promise<T> {
  const src = detectorFile(folder, `${folder}.js`);
  let request = requests.get(src);
  if (!request) {
    request = new Promise<T>((resolve, reject) => {
      const script = document.createElement('script');
      const fail = () => {
        script.remove();
        reject(new Error('The landmark detector could not load.'));
      };
      script.src = src;
      script.onerror = fail;
      script.onload = () => {
        const constructor = Reflect.get(window, name);
        if (typeof constructor === 'function') resolve(constructor as T);
        else fail();
      };
      document.head.append(script);
    }).catch(error => {
      requests.delete(src);
      throw error;
    });
    requests.set(src, request);
  }
  return request as Promise<T>;
}
